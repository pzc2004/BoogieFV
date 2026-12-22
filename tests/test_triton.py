import pathlib
import unittest

from boogiefv.speclock import SpecLockError
from boogiefv.triton import TritonError, verify_triton
from boogiefv.triton.concurrency import DEVICE, PROGRAM

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples" / "triton"


def source(name):
    return (EXAMPLES / name).read_text(encoding="utf-8")


def kernel(body, doc="    const: BLOCK = 8\n"):
    return ("import triton\nimport triton.language as tl\n\n\n"
            "@triton.jit\n"
            "def k(x_ptr, out_ptr, n, BLOCK: tl.constexpr):\n"
            f'    """triton-fv\n{doc}"""\n' + body)


class TestTritonExamples(unittest.TestCase):
    def test_vector_add(self):
        report, program = verify_triton(source("vector_add.py"))
        self.assertEqual(report.status, "PASS")
        self.assertEqual([name for name, _ in program.procedures],
                         ["add_kernel_lane", "add_kernel_disjoint_1", "add_kernel_cover_1",
                          "add_kernel_indep_1_1", "add_kernel_indep_2_1"])

    def test_scale(self):
        report, _ = verify_triton(source("scale.py"))
        self.assertEqual(report.status, "PASS")

    def test_relu(self):
        report, _ = verify_triton(source("relu.py"))
        self.assertEqual(report.status, "PASS")

    def test_inplace_add_has_independence_obligation(self):
        report, program = verify_triton(source("inplace_add.py"))
        self.assertEqual(report.status, "PASS")
        self.assertIn("inplace_add_kernel_indep_1_1",
                      [name for name, _ in program.procedures])

    def test_wrong_operator_fails_on_lane_procedure(self):
        report, _ = verify_triton(source("vector_add_bug.py"))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[add_kernel_lane]", failed[0].vc.description)
        self.assertTrue(failed[0].precondition_satisfied)

    def test_out_of_bounds_fails(self):
        report, _ = verify_triton(source("oob.py"))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[oob_kernel_lane]", failed[0].vc.description)

    def test_notes_list_trust_boundaries(self):
        _, program = verify_triton(source("vector_add.py"))
        self.assertTrue(any("disjoint" in note for note in program.notes))
        self.assertTrue(any("PTX" in note for note in program.notes))


def kernel2d(body, doc, signature="x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr"):
    return ("import triton\nimport triton.language as tl\n\n\n"
            "@triton.jit\n"
            f"def k({signature}):\n"
            f'    """triton-fv\n{doc}"""\n' + body)


ADD2D_DOC = """    const: BLOCK_M = 8
    const: BLOCK_N = 8
    size: x_ptr = 64
    size: out_ptr = 64
    disjoint: x_ptr out_ptr
    assumes: M >= 0 and N >= 0
    assumes: M <= n_programs0 * 8 and N <= n_programs1 * 8
    assumes: M <= 8 and N <= 8
    covers: out_ptr = m * 8 + n where 0 <= m and m < M and 0 <= n and n < N
    tiles: m = offs_m, n = offs_n
    ensures: not mask or read(out_ptr, offs_m * 8 + offs_n) == read(x_ptr, offs_m * 8 + offs_n)
"""

ADD2D_BODY = """    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    mask = (offs_m < M) and (offs_n < N)
    x = tl.load(x_ptr + offs_m * 8 + offs_n, mask=mask)
    tl.store(out_ptr + offs_m * 8 + offs_n, x, mask=mask)
"""


class TestTritonVacuity(unittest.TestCase):
    """规约空洞检查在 Triton 前端上：循环不变式太弱时，退出 VC 的前提恒假。"""

    HEAD = ("    pid = tl.program_id(axis=0)\n"
            "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "    acc = tl.full((BLOCK,), 0, tl.int32)\n")
    LOOP = ("    for i in range(BLOCK):\n"
            "        acc = acc + 1\n")
    DOC = ("    const: BLOCK = 4\n"
           "    size: out_ptr = 4\n"
           "    assumes: n_programs0 == 1\n"
           "    invariant: 0 <= i and i <= BLOCK and acc == i\n")

    def test_loop_in_an_infeasible_branch_is_flagged(self):
        """n <= 100 时 if (n > 100) 分支里的循环不可达：报出来，验证照常通过。"""
        body = (self.HEAD + "    if n > 100:\n"
                + "".join("    " + line for line in self.LOOP.splitlines(keepends=True))
                + "    tl.store(out_ptr + offs, acc)\n")
        doc = self.DOC + "    assumes: n <= 100\n    ensures: read(out_ptr, offs) == 0\n"
        report, _ = verify_triton(kernel(body, doc))
        self.assertEqual(report.status, "PASS")
        self.assertEqual(len(report.warnings), 1)
        self.assertIn("循环不可达", report.warnings[0]["description"])

    def test_complete_invariant_has_no_warning(self):
        body = self.HEAD + self.LOOP + "    tl.store(out_ptr + offs, acc)\n"
        doc = self.DOC + "    ensures: read(out_ptr, offs) == BLOCK\n"
        report, _ = verify_triton(kernel(body, doc))
        self.assertEqual(report.status, "PASS")
        self.assertEqual(report.warnings, [])

    def test_loop_examples_have_no_warnings(self):
        for name in ("maxpool1d.py", "loop_store.py"):
            with self.subTest(name):
                self.assertEqual(verify_triton(source(name))[0].warnings, [])


class TestTritonDivMod(unittest.TestCase):
    """Triton 的 // 与 % 按 C 的语义：商向零截断，余数与被除数同号。"""

    BODY = ("    pid = tl.program_id(axis=0)\n"
            "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "    mask = offs < n\n"
            "    x = tl.load(x_ptr + offs, mask=mask)\n"
            "    tl.store(out_ptr + offs, @EXPR@, mask=mask)\n")
    DOC = ("    const: BLOCK = 4\n"
           "    size: x_ptr = n\n"
           "    size: out_ptr = n\n"
           "    disjoint: x_ptr out_ptr\n"
           "    assumes: n >= 0\n"
           "    assumes: n <= n_programs0 * 4\n")

    def verify(self, expr, ensures, extra=""):
        body = self.BODY.replace("@EXPR@", expr)
        return verify_triton(kernel(body, self.DOC + extra + f"    ensures: {ensures}\n"))[0]

    def test_modulo_of_a_negative_dividend_can_be_negative(self):
        """x % 4 的余数与 x 同号：没有 x >= 0 的前提时，x % 4 >= 0 不成立。"""
        self.assertEqual(self.verify("x % 4", "not mask or read(out_ptr, offs) >= 0").status, "FAIL")
        self.assertEqual(self.verify("x % 4", "not mask or read(out_ptr, offs) >= 0",
                                     "    requires: not mask or read(x_ptr, offs) >= 0\n").status, "PASS")

    def test_floor_division_truncates_towards_zero(self):
        """x // 4 向零截断：4 * (x // 4) <= x 对负数不成立（x = -7 时是 -4 > -7）。"""
        self.assertEqual(self.verify("4 * (x // 4)", "not mask or read(out_ptr, offs) <= x").status, "FAIL")
        self.assertEqual(self.verify("4 * (x // 4)", "not mask or read(out_ptr, offs) <= x",
                                     "    requires: not mask or read(x_ptr, offs) >= 0\n").status, "PASS")

    def test_definition_of_modulo(self):
        """a % b = a - b * (a // b) 对所有整数成立。"""
        self.assertEqual(self.verify("x % 4",
                                     "not mask or read(out_ptr, offs) == x - 4 * (x // 4)").status, "PASS")
        self.assertEqual(self.verify("x % 4",
                                     "not mask or read(out_ptr, offs) == 4 * (x // 4) - x").status, "FAIL")

    def test_constexpr_division_follows_python(self):
        """两边都是编译期常量时走 Python 的语义：(-7) // 4 == -2。"""
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    mask = offs < n\n"
                "    tl.store(out_ptr + offs, (0 - 7) // 4, mask=mask)\n")
        doc = self.DOC + "    ensures: not mask or read(out_ptr, offs) == -2\n"
        self.assertEqual(verify_triton(kernel(body, doc))[0].status, "PASS")


class TestTriton2D(unittest.TestCase):
    def test_add2d(self):
        report, program = verify_triton(source("add2d.py"))
        self.assertEqual(report.status, "PASS")
        self.assertEqual([name for name, _ in program.procedures],
                         ["add2d_kernel_lane", "add2d_kernel_disjoint_1", "add2d_kernel_cover_1",
                          "add2d_kernel_indep_1_1", "add2d_kernel_indep_2_1"])

    def test_transpose(self):
        report, _ = verify_triton(source("transpose.py"))
        self.assertEqual(report.status, "PASS")

    def test_overlapping_tiles_fail_disjointness_and_coverage(self):
        report, _ = verify_triton(source("add2d_bug.py"))
        self.assertEqual(report.status, "FAIL")
        failed = [r.vc.description for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 2)
        self.assertIn("[add2d_kernel_disjoint_1]", failed[0])
        self.assertIn("[add2d_kernel_cover_1]", failed[1])

    def test_two_d_tile_with_one_d_grid(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]\n"
                "    offs_n = tl.arange(0, BLOCK_N)[None, :]\n"
                "    mask = (offs_m < M) and (offs_n < N)\n"
                "    x = tl.load(x_ptr + offs_m * 8 + offs_n, mask=mask)\n"
                "    tl.store(out_ptr + offs_m * 8 + offs_n, x, mask=mask)\n")
        doc = ADD2D_DOC.replace("N <= n_programs1 * 8", "N <= 8")
        report, _ = verify_triton(kernel2d(body, doc))
        self.assertEqual(report.status, "PASS")

    def test_coverage_counterexample_is_a_real_hole(self):
        # 列方向一个程序都没启动，却声明了非空的输出：每个地址都没人写
        doc = ADD2D_DOC.replace("N <= n_programs1 * 8", "N <= n_programs1 * 8 + 8")
        report, _ = verify_triton(kernel2d(ADD2D_BODY, doc))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[k_cover_1]", failed[0].vc.description)
        self.assertEqual(failed[0].counterexample["n_programs1"], 0)
        self.assertTrue(failed[0].precondition_satisfied)

    def test_notes_mention_fixed_stride(self):
        _, program = verify_triton(source("transpose.py"))
        self.assertTrue(any("步长" in note for note in program.notes))


class TestTriton2DRejects(unittest.TestCase):
    def test_bare_arange_mixed_with_two_d_tile_rejected(self):
        # 裸的 tl.arange 是一维 tile：与二维 tile 混用时 Triton 按右对齐广播，这里直接拒绝
        body = ADD2D_BODY.replace("tl.arange(0, BLOCK_N)[None, :]", "tl.arange(0, BLOCK_N)")
        with self.assertRaises(TritonError):
            verify_triton(kernel2d(body, ADD2D_DOC))

    def test_shape_mismatch_rejected(self):
        body = ADD2D_BODY.replace("tl.arange(0, BLOCK_N)[None, :]", "tl.arange(0, BLOCK_N)[:, None]")
        with self.assertRaises(TritonError):
            verify_triton(kernel2d(body, ADD2D_DOC))

    def test_unsupported_subscript_rejected(self):
        body = ADD2D_BODY.replace("tl.arange(0, BLOCK_N)[None, :]", "tl.arange(0, BLOCK_N)[0, None]")
        with self.assertRaises(TritonError):
            verify_triton(kernel2d(body, ADD2D_DOC))

    def test_missing_covers_in_two_d_rejected(self):
        doc = "".join(line for line in ADD2D_DOC.splitlines(keepends=True)
                      if not line.startswith(("    covers:", "    tiles:")))
        with self.assertRaises(TritonError):
            verify_triton(kernel2d(ADD2D_BODY, doc))

    def test_missing_tiles_rejected(self):
        doc = "".join(line for line in ADD2D_DOC.splitlines(keepends=True)
                      if not line.startswith("    tiles:"))
        with self.assertRaises(TritonError):
            verify_triton(kernel2d(ADD2D_BODY, doc))

    def test_tiles_not_matching_the_kernel_rejected(self):
        # 两个程序号都取 axis=0：列方向没有独立的程序号，tiles: 的提示对不上
        body = ADD2D_BODY.replace("tl.program_id(axis=1)", "tl.program_id(axis=0)")
        with self.assertRaises(TritonError):
            verify_triton(kernel2d(body, ADD2D_DOC))

    def test_tiles_for_unknown_coordinate_rejected(self):
        doc = ADD2D_DOC.replace("tiles: m = offs_m, n = offs_n", "tiles: m = offs_m, k = offs_n")
        with self.assertRaises(TritonError):
            verify_triton(kernel2d(ADD2D_BODY, doc))

    def test_program_id_axis_two_rejected(self):
        body = ADD2D_BODY.replace("tl.program_id(axis=1)", "tl.program_id(axis=2)")
        with self.assertRaises(TritonError):
            verify_triton(kernel2d(body, ADD2D_DOC))

    def test_symbolic_divisor_rejected(self):
        body = ADD2D_BODY.replace("offs_m * 8 + offs_n", "offs_m * 8 + offs_n % N")
        with self.assertRaises(TritonError):
            verify_triton(kernel2d(body, ADD2D_DOC))


class TestTritonDataDependent(unittest.TestCase):
    def test_gather(self):
        report, _ = verify_triton(source("gather.py"))
        self.assertEqual(report.status, "PASS")

    def test_scatter_add_rejected_by_side_conditions(self):
        # 逐 lane 过程通过：每个 lane 自己的读和写都对。失败的是三条旁条件。
        report, _ = verify_triton(source("scatter_add.py"))
        self.assertEqual(report.status, "FAIL")
        failed = [r.vc.description for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 3)
        self.assertIn("[scatter_add_kernel_disjoint_1]", failed[0])
        self.assertIn("[scatter_add_kernel_cover_1]", failed[1])
        self.assertIn("[scatter_add_kernel_indep_3_1]", failed[2])

    def test_gather_without_index_bound_fails_on_bounds_assert(self):
        text = source("gather.py").replace(
            "    requires: not mask or (0 <= read(idx_ptr, offsets) and read(idx_ptr, offsets) < n_vocab)\n", "")
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "assert")
        self.assertIn("x_ptr", failed[0].vc.description)
        self.assertEqual(failed[0].vc.line, 21)   # 去掉 requires 行后 x = tl.load(x_ptr + idx) 的行号

    def test_requires_cannot_use_variable_defined_after_a_load(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    idx = tl.load(x_ptr + offs)\n"
                "    tl.store(out_ptr + offs, idx)\n")
        doc = "    const: BLOCK = 8\n    requires: read(out_ptr, offs) == idx\n"
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, doc))


class TestTritonSourceLines(unittest.TestCase):
    """失败 VC 的行号是内核源码行号，不是生成的 Boogie++ 行号。"""

    def test_out_of_bounds_reports_the_failing_load(self):
        report, _ = verify_triton(source("oob.py"))
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(failed[0].vc.kind, "assert")
        self.assertEqual(failed[0].vc.line, 18)
        self.assertIn("访存越界", failed[0].vc.description)
        self.assertIn("x_ptr", failed[0].vc.description)

    def test_wrong_value_reports_the_store(self):
        report, _ = verify_triton(source("vector_add_bug.py"))
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(failed[0].vc.kind, "entry")
        self.assertEqual(failed[0].vc.line, 23)

    def test_side_conditions_report_the_store(self):
        report, _ = verify_triton(source("add2d_bug.py"))
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual([r.vc.line for r in failed], [30, 30])

    def test_independence_reports_the_load(self):
        report, _ = verify_triton(source("scatter_add.py"))
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual([r.vc.line for r in failed], [24, 24, 23])


COUNT_DOC = ("    const: BLOCK = 4\n"
             "    invariant: 0 <= i and i <= 4 and acc == i\n"
             "    ensures: read(out_ptr, offs) == 4\n")
COUNT_BODY = ("    pid = tl.program_id(axis=0)\n"
              "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
              "    acc = tl.full((BLOCK,), 0, tl.int32)\n"
              "    for i in range(BLOCK):\n"
              "        acc = acc + 1\n"
              "    tl.store(out_ptr + offs, acc)\n")
LOOP_LOAD_DOC = ("    const: BLOCK = 4\n"
                 "    size: x_ptr = n\n"
                 "    size: out_ptr = n\n"
                 "    disjoint: x_ptr out_ptr\n"
                 "    assumes: n >= 0\n"
                 "    assumes: n <= n_programs0 * 4\n"
                 "    invariant: 0 <= i and i <= 2\n")


class TestTritonLoops(unittest.TestCase):
    def test_maxpool1d(self):
        report, program = verify_triton(source("maxpool1d.py"))
        self.assertEqual(report.status, "PASS")
        kinds = [r.vc.kind for r in report.results]
        self.assertEqual(kinds, ["entry", "preserve", "exit", "entry", "entry"])

    def test_counting_loop(self):
        report, _ = verify_triton(kernel(COUNT_BODY, COUNT_DOC))
        self.assertEqual(report.status, "PASS")

    def test_wrong_trip_count_fails_at_exit(self):
        body = COUNT_BODY.replace("for i in range(BLOCK):", "for i in range(BLOCK - 1):")
        report, _ = verify_triton(kernel(body, COUNT_DOC))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "exit")
        self.assertEqual(failed[0].counterexample["i"], 3)

    def test_two_loops_named_invariants(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    acc = tl.full((BLOCK,), 0, tl.int32)\n"
                "    for i in range(2):\n"
                "        acc = acc + 1\n"
                "    for k in range(2):\n"
                "        acc = acc + 1\n"
                "    tl.store(out_ptr + offs, acc)\n")
        doc = ("    const: BLOCK = 4\n"
               "    invariant i: 0 <= i and i <= 2 and acc == i\n"
               "    invariant k: 0 <= k and k <= 2 and acc == 2 + k\n"
               "    ensures: read(out_ptr, offs) == 4\n")
        report, _ = verify_triton(kernel(body, doc))
        self.assertEqual(report.status, "PASS")
        with self.assertRaises(TritonError):   # 多个循环时必须写明是哪个循环的
            verify_triton(kernel(body, doc.replace("invariant i:", "invariant:")))

    def test_missing_invariant_rejected(self):
        with self.assertRaises(TritonError):
            verify_triton(kernel(COUNT_BODY, "    const: BLOCK = 4\n"))

    def test_store_in_loop_with_invariant_address(self):
        body = COUNT_BODY.replace("    tl.store(out_ptr + offs, acc)\n", "").replace(
            "        acc = acc + 1\n", "        acc = acc + 1\n        tl.store(out_ptr + offs, acc)\n")
        # 循环里写了内存：不变式要说清楚循环结束时内存里是什么
        doc = COUNT_DOC.replace("    invariant: 0 <= i and i <= 4 and acc == i\n",
                                "    invariant: 0 <= i and i <= 4 and acc == i\n"
                                "    invariant: i == 0 or read(out_ptr, offs) == acc\n")
        report, _ = verify_triton(kernel(body, doc))
        self.assertEqual(report.status, "PASS")

    def test_store_in_loop_with_loop_dependent_address_rejected(self):
        body = COUNT_BODY.replace("        acc = acc + 1\n",
                                  "        acc = acc + 1\n        tl.store(out_ptr + offs + i, acc)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, COUNT_DOC))

    def test_store_in_loop_to_pointer_loaded_in_loop_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    for i in range(BLOCK):\n"
                "        x = tl.load(x_ptr + offs + i)\n"
                "        tl.store(x_ptr + offs, x)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, COUNT_DOC))

    def test_loop_load_with_iteration_independent_address(self):
        """循环里的读取，地址不随迭代变化：按普通读取进旁条件。"""
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    mask = offs < n\n"
                "    for i in range(2):\n"
                "        x = tl.load(x_ptr + offs, mask=mask)\n"
                "    tl.store(out_ptr + offs, x, mask=mask)\n")
        report, program = verify_triton(kernel(body, LOOP_LOAD_DOC))
        self.assertEqual(report.status, "PASS")
        self.assertIn("k_indep_1_1", [name for name, _ in program.procedures])

    def test_loop_load_racing_with_an_earlier_store_is_caught(self):
        """循环里读的那一格，别的 lane 在循环之前写过：读写独立旁条件拒收
        （循环里的读取不进旁条件时，这种竞争查不出来）。"""
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    mask = offs < n\n"
                "    tl.store(x_ptr + offs + 1, 0, mask=offs + 1 < n)\n"
                "    for i in range(2):\n"
                "        x = tl.load(x_ptr + offs, mask=mask)\n"
                "    tl.store(out_ptr + offs, x, mask=mask)\n")
        report, _ = verify_triton(kernel(body, LOOP_LOAD_DOC))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertTrue(any("_indep_" in r.vc.description for r in failed))

    def test_store_in_loop_and_after_loop(self):
        """循环里写、循环外又写同一个指针：地址与迭代无关，两次写入按程序顺序先后发生。"""
        body = COUNT_BODY.replace("        acc = acc + 1\n",
                                  "        acc = acc + 1\n        tl.store(out_ptr + offs, acc)\n")
        report, program = verify_triton(kernel(body, COUNT_DOC))
        self.assertEqual(report.status, "PASS")
        self.assertIn("k_disjoint_1_2", [name for name, _ in program.procedures])

    def test_loop_variable_in_post_loop_address_rejected(self):
        body = COUNT_BODY.replace("tl.store(out_ptr + offs, acc)",
                                  "tl.store(out_ptr + offs + i, acc)")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, COUNT_DOC))

    def test_load_in_loop_and_store_to_same_pointer_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    acc = tl.full((BLOCK,), 0, tl.int32)\n"
                "    for i in range(BLOCK):\n"
                "        acc = acc + tl.load(x_ptr + offs + i)\n"
                "    tl.store(x_ptr + offs, acc)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, COUNT_DOC))

    def test_malformed_loops_rejected(self):
        cases = [
            COUNT_BODY.replace("for i in range(BLOCK):", "for i in range(BLOCK, 0, -1):"),     # 步长为负
            COUNT_BODY.replace("for i in range(BLOCK):", "for i in range(0, BLOCK, n):"),      # 步长不是常量
            COUNT_BODY.replace("for i in range(BLOCK):", "for i in range(BLOCK):\n        i = i + 1"),  # 改循环变量
            COUNT_BODY.replace("for i in range(BLOCK):", "for i in range(BLOCK + acc):"),      # 边界依赖循环里会变的量
            COUNT_BODY.replace("for i in range(BLOCK):", "for i in [0, 1]:"),                  # 不是 range
        ]
        for body in cases:
            with self.assertRaises(TritonError):
                verify_triton(kernel(body, COUNT_DOC))

    def test_bounded_quantifier_misuse_rejected(self):
        for cond in ("all(read(x_ptr, offs) > 0)", "all(read(x_ptr, offs + j) > 0 for j in range(n) if n > 0)",
                     "all(read(x_ptr, offs + j) > 0 for j in [0, 1])"):
            doc = ("    const: BLOCK = 4\n"
                   "    invariant: 0 <= i and i <= 4\n"
                   f"    ensures: {cond}\n")
            with self.assertRaises(TritonError):
                verify_triton(kernel(COUNT_BODY, doc))


SCALAR_MAX = """
import triton
import triton.language as tl


@triton.jit
def scalar_max_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    \"\"\"triton-fv
    const: BLOCK = 16
    size: x_ptr = 256
    size: out_ptr = 16
    disjoint: x_ptr out_ptr
    assumes: n_programs0 <= 16
    covers: out_ptr = r where 0 <= r and r < n_programs0
    tiles: r = pid
    ensures: all(read(out_ptr, pid) >= read(x_ptr, pid * 16 + j) for j in range(16))
    ensures: read(out_ptr, pid) == -2147483648 or any(read(out_ptr, pid) == read(x_ptr, pid * 16 + j) for j in range(16))
    \"\"\"
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    m = tl.max(x, axis=0)
    tl.store(out_ptr + pid, m)
"""


class TestTritonReduce(unittest.TestCase):
    def test_tile_max(self):
        report, _ = verify_triton(source("tile_max.py"))
        self.assertEqual(report.status, "PASS")
        self.assertEqual([r.vc.kind for r in report.results],
                         ["entry", "preserve", "exit", "entry", "entry", "entry"])

    def test_min_instead_of_max_fails(self):
        text = source("tile_max.py").replace("tl.max(x, axis=1)", "tl.min(x, axis=1)")
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "exit")
        self.assertIn("[tile_max_kernel_lane]", failed[0].vc.description)

    def test_scalar_store_of_uniform_value_passes(self):
        """一维 tile 归约成标量后写到 out_ptr + pid：同一程序的所有 lane 写同一个地址、同一个值。"""
        report, program = verify_triton(SCALAR_MAX)
        self.assertEqual(report.status, "PASS")
        self.assertTrue(any("与 __lane0 无关" in note for note in program.notes))

    def test_scalar_store_of_lane_values_is_a_race(self):
        """同样的写法，但每个 lane 写的值不同：不同 lane 写同一个地址，判为冲突。"""
        text = SCALAR_MAX.replace("    tl.store(out_ptr + pid, m)\n", "    tl.store(out_ptr + pid, x)\n")
        text = "".join(line for line in text.splitlines(keepends=True)
                       if not line.startswith("    ensures:"))   # 去掉功能后条件，只留内存安全
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "entry")
        self.assertIn("[scalar_max_kernel_disjoint_1]", failed[0].vc.description)

    def test_subscript_on_tile_value_rejected(self):
        text = source("tile_max.py").replace(
            "    tl.store(out_ptr + rows * STRIDE, m, mask=mask)\n",
            "    tl.store(out_ptr + rows * STRIDE, m[None, :], mask=mask)\n")
        with self.assertRaises(TritonError):
            verify_triton(text)

    def test_reduce_misuse_rejected(self):
        cases = {
            "带掩码的输入": "x = tl.load(x_ptr + offs_m * STRIDE + offs_n, mask=mask)",
            "不是直接来自 tl.load": "m = tl.max(x + 0, axis=1)",
            "axis 超出维数": "m = tl.max(x, axis=2)",
            "axis 不是常量": "m = tl.max(x, axis=M)",
        }
        base = source("tile_max.py")
        old_lines = ("    x = tl.load(x_ptr + offs_m * STRIDE + offs_n)\n"
                     "    m = tl.max(x, axis=1)  # 每行在 16 列里取最大值，结果是一列\n")
        for name, line in cases.items():
            text = base.replace(old_lines, f"    {line}\n")
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(text)


class TestTritonSum(unittest.TestCase):
    """tl.sum 与规约里的 sum(p, a, b)：p[a] + … + p[b-1]。"""

    def test_row_sum(self):
        report, program = verify_triton(source("row_sum.py"))
        self.assertEqual(report.status, "PASS")
        self.assertTrue(any("sum(p, a, b)" in note for note in program.notes))

    def test_blocksum(self):
        report, _ = verify_triton(source("blocksum.py"))
        self.assertEqual(report.status, "PASS")

    def test_wrong_sum_fails(self):
        text = source("blocksum.py").replace("s = tl.sum(x, axis=0)", "s = tl.sum(x, axis=0) + 1")
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertIn("blocksum_kernel_lane", failed[0].vc.description)

    def test_sum_of_another_range_fails(self):
        # 后条件说成另一段的和：x_ptr 的元素没被读到
        text = source("blocksum.py").replace("sum(x_ptr, pid * 128, pid * 128 + 128)",
                                             "sum(x_ptr, 0, 128)")
        report, _ = verify_triton(text)
        self.assertNotEqual(report.status, "PASS")

    def test_float_sum_needs_a_float_result(self):
        # f32 的和与 int 的 read 不能直接比较：类型不一致
        text = source("row_sum.py").replace(
            "    size: x_ptr = 1024\n", "    dtype: x_ptr = f32\n    size: x_ptr = 1024\n")
        with self.assertRaises(TritonError):
            verify_triton(text)


class TestTritonFloatSum(unittest.TestCase):
    """f32 的 tl.sum：加法按未解释函数建模（只固定求和顺序），结果用 samebits 比较。"""

    def kernel(self, ensures, block_n=4, load="    x = tl.load(x_ptr + offs_m * STRIDE + offs_n)\n"):
        return ("import triton\nimport triton.language as tl\n\n\n"
                "@triton.jit\n"
                "def row_sum_f32(x_ptr, out_ptr, M, BLOCK_M: tl.constexpr,"
                " BLOCK_N: tl.constexpr, STRIDE: tl.constexpr):\n"
                '    """triton-fv\n'
                "    const: BLOCK_M = 4\n"
                f"    const: BLOCK_N = {block_n}\n"
                "    const: STRIDE = 8\n"
                "    size: x_ptr = 64\n"
                "    size: out_ptr = 64\n"
                "    dtype: x_ptr = f32\n"
                "    dtype: out_ptr = f32\n"
                "    disjoint: x_ptr out_ptr\n"
                "    assumes: M == n_programs0 * 4\n"
                "    assumes: M <= 8\n"
                "    covers: out_ptr = r * 8 where 0 <= r and r < M\n"
                "    tiles: r = rows\n"
                f"    ensures: {ensures}\n"
                '    """\n'
                "    pid = tl.program_id(axis=0)\n"
                "    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]\n"
                "    offs_n = tl.arange(0, BLOCK_N)[None, :]\n"
                "    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)\n"
                "    mask = rows < M\n"
                + load +
                "    s = tl.sum(x, axis=1)\n"
                "    tl.store(out_ptr + rows * STRIDE, s, mask=mask)\n")

    def test_row_sum_f32_passes(self):
        ensures = ("not mask or samebits(read(out_ptr, rows * 8),"
                   " sum(x_ptr, rows * 8, rows * 8 + 4))")
        report, program = verify_triton(self.kernel(ensures))
        self.assertEqual(report.status, "PASS")
        self.assertTrue(any("samebits" in note for note in program.notes))

    def test_wrong_range_fails(self):
        # 少算一列：后条件说的和与算出来的不是同一个
        ensures = ("not mask or samebits(read(out_ptr, rows * 8),"
                   " sum(x_ptr, rows * 8, rows * 8 + 3))")
        report, _ = verify_triton(self.kernel(ensures))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertIn("row_sum_f32_lane", failed[0].vc.description)
        self.assertTrue(failed[0].counterexample)

    def test_equality_spec_fails(self):
        # == 遇 NaN 为假：输入里有 NaN 时不成立（要用 samebits）
        ensures = "not mask or read(out_ptr, rows * 8) == sum(x_ptr, rows * 8, rows * 8 + 4)"
        report, _ = verify_triton(self.kernel(ensures))
        self.assertEqual(report.status, "FAIL")

    def test_masked_input_rejected(self):
        ensures = ("not mask or samebits(read(out_ptr, rows * 8),"
                   " sum(x_ptr, rows * 8, rows * 8 + 4))")
        load = "    x = tl.load(x_ptr + offs_m * STRIDE + offs_n, mask=offs_m < M)\n"
        with self.assertRaises(TritonError):
            verify_triton(self.kernel(ensures, load=load))

    def test_max_on_float_rejected(self):
        ensures = "not mask or read(out_ptr, rows * 8) == 0.0"
        text = self.kernel(ensures).replace("s = tl.sum(x, axis=1)", "s = tl.max(x, axis=1)")
        with self.assertRaises(TritonError):
            verify_triton(text)


    def test_rejected(self):
        base = source("blocksum.py")
        load = "    x = tl.load(x_ptr + offsets)\n"
        cases = {
            "步长不是 1": base.replace("x_ptr + offsets", "x_ptr + offsets * 2"),
            "带掩码的输入": base.replace(load, "    x = tl.load(x_ptr + offsets, mask=mask)\n"),
            "sum 的第一个参数不是指针": base.replace("sum(x_ptr, pid * 128, pid * 128 + 128)",
                                            "sum(pid, pid * 128, pid * 128 + 128)"),
            "sum 的参数个数不对": base.replace("sum(x_ptr, pid * 128, pid * 128 + 128)",
                                      "sum(x_ptr, pid * 128)"),
            "sum 的边界是浮点": base.replace("sum(x_ptr, pid * 128, pid * 128 + 128)",
                                     "sum(x_ptr, pid * 128, pid * 128 + 128.0)"),
            "规约里出现 tl.sum": base.replace("sum(x_ptr, pid * 128, pid * 128 + 128)",
                                      "tl.sum(x, axis=0)"),
        }
        for name, text in cases.items():
            assert text != base, name
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(text)


class TestTritonFloat(unittest.TestCase):
    """dtype: <指针> = f32：IEEE 754 单精度。"""

    def test_clamp(self):
        report, program = verify_triton(source("clamp.py"))
        self.assertEqual(report.status, "PASS")
        self.assertTrue(any("IEEE 754" in note for note in program.notes))

    def test_add_is_bounded_and_finite(self):
        report, program = verify_triton(source("add_f32.py"))
        self.assertEqual(report.status, "PASS")
        self.assertEqual(program.overflow, "f32")

    def test_unbounded_inputs_are_not_finite(self):
        # 去掉输入范围和后条件，只留 overflow: f32：输入可以是 1e38 + 1e38，结果溢出成无穷
        text = "".join(line for line in source("add_f32.py").splitlines(keepends=True)
                       if not line.startswith("    requires:") and not line.startswith("    ensures:"))
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "overflow")
        self.assertIn("不是有限值", failed[0].vc.description)
        store_line = next(i for i, line in enumerate(text.splitlines(), 1) if "tl.store" in line)
        self.assertEqual(failed[0].vc.line, store_line)   # 定位到 tl.store 那一行
        # 有输入范围时结果有限：上限 1.0 + 1.0 = 2.0 远小于 f32 的上限
        report, _ = verify_triton(source("add_f32.py"))
        self.assertEqual(report.status, "PASS")

    def test_relu(self):
        report, _ = verify_triton(source("relu_f32.py"))
        self.assertEqual(report.status, "PASS")

    def test_rounding_is_single_precision(self):
        # 2^24 + 1 在单精度里舍入回 2^24：实数语义下这个后条件不成立
        text = source("add_f32.py").replace("x + y, mask=mask", "x + y + 1.0, mask=mask")
        text = "".join(line for line in text.splitlines(keepends=True)
                       if not line.startswith("    requires:") and not line.startswith("    ensures:"))
        text = text.replace('    """\n    pid',
                            "    requires: not mask or (read(x_ptr, offsets) == 16777216.0"
                            " and read(y_ptr, offsets) == 0.0)\n"
                            "    ensures: not mask or read(out_ptr, offsets) == 16777216.0\n"
                            '    """\n    pid')
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "PASS")

    def test_maxnum_ignores_a_single_nan(self):
        base = source("clamp.py")
        text = base.replace("y = tl.minimum(tl.maximum(x, lo), hi)",
                            "y = tl.maximum(x, lo)")
        text = "".join(line for line in text.splitlines(keepends=True)
                       if not line.startswith("    requires:") and not line.startswith("    ensures:")
                       and not line.startswith("    assumes: isfinite(lo)"))   # lo 可以是 NaN
        text = text.replace('    """\n    pid', (
            "    ensures: not mask or (read(out_ptr, offsets) == read(x_ptr, offsets)"
            " or read(out_ptr, offsets) == lo or (isnan(read(x_ptr, offsets)) and isnan(lo)))\n"
            '    """\n    pid'))
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "PASS")
        # 少了"两个都是 NaN"这一种情况：x 和 lo 都是 NaN 时结果是 NaN，与谁都不相等
        text = text.replace(" or (isnan(read(x_ptr, offsets)) and isnan(lo))", "")
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(failed[0].vc.kind, "entry")

    def test_int_literal_is_promoted(self):
        text = source("relu_f32.py").replace("y = tl.where(x > 0.0, x, 0.0)", "y = x * 2")
        text = "".join(line for line in text.splitlines(keepends=True)
                       if not line.startswith("    ensures:"))
        text = text.replace('    """\n    pid',
                            "    ensures: not mask or samebits(read(out_ptr, offsets), read(x_ptr, offsets) * 2.0)\n"
                            '    """\n    pid')
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "PASS")
        # x 是 NaN 时 x * 2 也是 NaN，而 NaN == NaN 为假：后条件里写 == 就不成立
        text = text.replace("samebits(read(out_ptr, offsets), read(x_ptr, offsets) * 2.0)",
                            "read(out_ptr, offsets) == read(x_ptr, offsets) * 2.0")
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")

    def test_rejected(self):
        # (文件, 第一次替换的原文, 替换成, 第二次替换的原文, 替换成)
        cases = {
            "浮点值写入 int 指针": ("add_f32.py", "    dtype: out_ptr = f32\n", "", "", ""),
            "浮点地址偏移": ("add_f32.py", "", "", "out_ptr + offsets", "out_ptr + offsets + x"),
            "int 标量与浮点混用": ("clamp.py", "    dtype: lo = f32\n", "", "x", "x * n_elements"),
            "浮点 tile 归约": ("relu_f32.py", "", "", "y = tl.where(x > 0.0, x, 0.0)",
                            "y = tl.max(x, axis=0)"),
            "dtype 不是 f32 / int": ("relu_f32.py", "", "", "    dtype: x_ptr = f32\n",
                                     "    dtype: x_ptr = f64\n"),
            "dtype 指向不存在的参数": ("relu_f32.py", "", "", "    dtype: x_ptr = f32\n",
                                    "    dtype: z_ptr = f32\n"),
            "overflow 类型不对": ("relu_f32.py", "", "", "    dtype: x_ptr = f32\n",
                                "    dtype: x_ptr = f32\n    overflow: f16\n"),
            "浮点用 //": ("add_f32.py", "", "", "x + y", "x // y"),
        }
        for name, (name_file, old1, new1, old2, new2) in cases.items():
            text = source(name_file)
            assert old1 in text and old2 in text, name
            text = text.replace(old1, new1).replace(old2, new2)
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(text)


class TestTritonOverflow(unittest.TestCase):
    def test_bounded_kernel_passes(self):
        report, program = verify_triton(source("vector_add_ovf.py"))
        self.assertEqual(report.status, "PASS")
        self.assertEqual(program.overflow, "int32")

    def test_unbounded_inputs_overflow(self):
        text = "".join(line for line in source("vector_add_ovf.py").splitlines(keepends=True)
                       if not line.startswith("    requires:"))
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "overflow")
        self.assertIn("int32", failed[0].vc.description)
        self.assertEqual(failed[0].vc.line, 24)   # 去掉两行 requires 后 out = x + y 的行号

    def test_unbounded_grid_overflows_the_offsets(self):
        text = source("vector_add_ovf.py").replace("    assumes: n_programs0 <= 16777216\n", "")
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "overflow")
        self.assertEqual(failed[0].vc.line, 21)   # 去掉一行 assumes 后 offsets = pid * BLOCK_SIZE + ... 的行号

    def test_flag_turns_the_check_on(self):
        report, _ = verify_triton(source("vector_add.py"), overflow=True)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(failed[0].vc.kind, "overflow")
        report, _ = verify_triton(source("vector_add.py"))
        self.assertEqual(report.status, "PASS")

    def test_unknown_width_rejected(self):
        with self.assertRaises(TritonError):
            verify_triton(source("vector_add.py").replace(
                "    const: BLOCK_SIZE = 128\n", "    const: BLOCK_SIZE = 128\n    overflow: int16\n"))


COPY_DOC = ("    const: BLOCK = 8\n"
            "    size: x_ptr = n\n"
            "    size: out_ptr = n\n"
            "    assumes: n >= 0\n"
            "    assumes: n <= n_programs0 * 8\n"
            "    ensures: not mask or read(out_ptr, offs) == read(x_ptr, offs)\n")
COPY_BODY = ("    pid = tl.program_id(axis=0)\n"
             "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
             "    mask = offs < n\n"
             "    x = tl.load(x_ptr + offs, mask=mask)\n"
             "    tl.store(out_ptr + offs, x, mask=mask)\n")
SHIFT_BODY = COPY_BODY.replace("tl.store(out_ptr + offs, x, mask=mask)",
                               "tl.store(out_ptr + offs + 1, x, mask=mask)")


class TestTritonAliasing(unittest.TestCase):
    """所有指针共用一张内存图：指针之间是否重叠由地址决定，不再是启动假设。"""

    def test_undeclared_pair_is_treated_as_maybe_overlapping(self):
        report, _ = verify_triton(kernel(COPY_BODY, COPY_DOC))
        self.assertEqual(report.status, "FAIL")
        failed = [r.vc.description for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[k_indep_1_1]", failed[0])

    def test_declared_disjoint_passes(self):
        report, _ = verify_triton(kernel(COPY_BODY, COPY_DOC.replace(
            "    assumes: n >= 0\n", "    disjoint: x_ptr out_ptr\n    assumes: n >= 0\n")))
        self.assertEqual(report.status, "PASS")

    def test_in_place_copy_passes_without_disjoint(self):
        # 不声明 disjoint: 时两个指针可以任意错位重叠：x_ptr = -9、out_ptr = 0 时
        # lane 9 读的 x[9] 和 lane 0 写的 out[0] 是同一个地址，验证器必须拒收
        report, _ = verify_triton(kernel(COPY_BODY, COPY_DOC))
        self.assertEqual(report.status, "FAIL")
        self.assertIn("[k_indep_1_1]",
                      [r.vc.description for r in report.results if r.status == "invalid"][0])

    def test_in_place_copy_passes_when_bases_are_equal(self):
        # 原地拷贝：两个指针指向同一块内存，每个 lane 读的是自己那个地址
        doc = COPY_DOC.replace("    assumes: n >= 0\n", "    assumes: n >= 0\n    assumes: out_ptr == x_ptr\n")
        report, _ = verify_triton(kernel(COPY_BODY, doc))
        self.assertEqual(report.status, "PASS")

    def test_shifted_store_conflicts_with_other_lanes_reads(self):
        # 写入地址比读取地址大 1：别的 lane 写的就是本 lane 读的，x_ptr 与 out_ptr 重叠时是竞态
        doc = ("    const: BLOCK = 8\n"
               "    size: x_ptr = n\n"
               "    size: out_ptr = n + 1\n"
               "    assumes: n >= 0\n"
               "    assumes: n <= n_programs0 * 8\n"
               "    covers: out_ptr = i + 1 where 0 <= i and i < n\n"
               "    tiles: i = offs\n"
               "    ensures: not mask or read(out_ptr, offs + 1) == read(x_ptr, offs)\n")
        report, _ = verify_triton(kernel(SHIFT_BODY, doc))
        self.assertEqual(report.status, "FAIL")
        failed = [r.vc.description for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[k_indep_1_1]", failed[0])

    def test_disjoint_needs_sizes(self):
        doc = COPY_DOC.replace("    size: out_ptr = n\n", "    disjoint: x_ptr out_ptr\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(COPY_BODY, doc))

    def test_disjoint_rejects_unknown_pointer(self):
        doc = COPY_DOC.replace("    assumes: n >= 0\n", "    disjoint: x_ptr y_ptr\n    assumes: n >= 0\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(COPY_BODY, doc))


class TestTritonMultiKernel(unittest.TestCase):
    def test_concurrent_phase_on_disjoint_buffers(self):
        report, program = verify_triton(source("multi_kernel.py"))
        self.assertEqual(report.status, "PASS")
        self.assertIn("module", program.spec)
        self.assertEqual(set(program.spec["kernels"]), {"scale_kernel", "add_kernel", "relu_kernel"})
        self.assertTrue(any("并发阶段" in note for note in program.notes))

    def test_concurrent_read_after_write_rejected(self):
        # relu 读的 x_ptr 就是 add 写的 out_ptr，两个内核并发启动就是竞态
        with self.assertRaises(TritonError) as ctx:
            verify_triton(source("multi_kernel_bug.py"))
        self.assertIn("并发启动", str(ctx.exception))
        self.assertIn("add_kernel.out_ptr", str(ctx.exception))
        self.assertIn("relu_kernel.x_ptr", str(ctx.exception))

    def test_same_pipeline_sequential_passes(self):
        text = source("multi_kernel_bug.py").replace("launch: add_kernel relu_kernel", "launch: add_kernel; relu_kernel")
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "PASS")

    def test_schedule_errors(self):
        bug = source("multi_kernel_bug.py")
        cases = {
            "引用未定义的内核": bug.replace("launch: add_kernel relu_kernel", "launch: add_kernel relu_kernel fill"),
            "有内核没写进 launch": bug.replace("launch: add_kernel relu_kernel", "launch: add_kernel"),
            "同一个内核出现两次": bug.replace("launch: add_kernel relu_kernel", "launch: add_kernel; add_kernel relu_kernel"),
            "多个内核却没写 launch": bug.split('"""', 2)[2],
            "disjoint 指向不存在的指针": bug.replace("launch: add_kernel relu_kernel",
                                                  "launch: add_kernel; relu_kernel\n"
                                                  "disjoint: add_kernel.out_ptr relu_kernel.y_ptr"),
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(text)

    def test_wrong_kernel_still_caught(self):
        text = source("multi_kernel.py").replace("    out = x + y\n", "    out = x - y\n")
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "FAIL")
        failed = [r.vc.description for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[add_kernel_lane]", failed[0])


class TestTritonAtomic(unittest.TestCase):
    FUNCTIONAL = ("    ensures: all(read(out_ptr, i) == old_read(out_ptr, i)"
                  " + atomic_sum(out_ptr, i) for i in range(n_vocab))\n")

    def safety_only(self):
        """去掉功能规约的版本：只验证内存安全。"""
        return "".join(line for line in source("atomic_scatter_add.py").splitlines(keepends=True)
                       if not line.startswith("    ensures:"))

    def test_atomic_scatter_add_passes(self):
        report, program = verify_triton(source("atomic_scatter_add.py"))
        self.assertEqual(report.status, "PASS")
        # 原子操作之间不生成冲突旁条件；它与两次普通读取之间各有一条；功能规约在顺序化的整核过程里
        self.assertEqual([name for name, _ in program.procedures],
                         ["atomic_scatter_add_kernel_lane",
                          "atomic_scatter_add_kernel_atomic",
                          "atomic_scatter_add_kernel_indep_1_1",
                          "atomic_scatter_add_kernel_indep_2_1"])
        self.assertTrue(any("atomic_sum" in note for note in program.notes))

    def test_safety_only_without_atomic_sum(self):
        report, program = verify_triton(self.safety_only())
        self.assertEqual(report.status, "PASS")
        self.assertEqual([name for name, _ in program.procedures],
                         ["atomic_scatter_add_kernel_lane",
                          "atomic_scatter_add_kernel_indep_1_1",
                          "atomic_scatter_add_kernel_indep_2_1"])
        self.assertTrue(any("只验证内存安全" in note for note in program.notes))

    def test_malformed_functional_spec_rejected(self):
        text = source("atomic_scatter_add.py").replace(
            "old_read(out_ptr, i) + atomic_sum(out_ptr, i)", "old_read(out_ptr, i) + atomic_sum(out_ptr, i) + 1")
        with self.assertRaises(TritonError):
            verify_triton(text)

    def test_contribution_depending_on_atomic_result_rejected(self):
        text = source("atomic_scatter_add.py").replace(
            "    tl.atomic_add(out_ptr + idx, x, mask=mask)",
            "    first = tl.atomic_add(out_ptr + idx, x, mask=mask)\n"
            "    tl.atomic_add(out_ptr + idx, first, mask=mask)")
        with self.assertRaises(TritonError):
            verify_triton(text)

    def test_atomic_sum_must_be_a_balance(self):
        # atomic_sum 目前只支持"最终值 = 旧值 + 贡献之和"这一种写法
        text = source("atomic_scatter_add.py").replace(
            "    ensures: all(read(out_ptr, i) == old_read(out_ptr, i)"
            " + atomic_sum(out_ptr, i) for i in range(n_vocab))\n",
            "    ensures: all(atomic_sum(out_ptr, i) >= 0 for i in range(n_vocab))\n")
        with self.assertRaises(TritonError):
            verify_triton(text)

    def test_atomic_sum_rejected(self):
        cases = {
            "atomic_sum 用在没被原子加写的指针上": self.safety_only().replace(
                "    requires: not mask or (0 <= read(idx_ptr, offsets) and read(idx_ptr, offsets) < n_vocab)\n",
                "    requires: not mask or (0 <= read(idx_ptr, offsets) and read(idx_ptr, offsets) < n_vocab)\n"
                "    ensures: read(x_ptr, 0) == atomic_sum(x_ptr, 0)\n"),
            "atomic_sum 的参数个数不对": source("atomic_scatter_add.py").replace(
                "atomic_sum(out_ptr, i)", "atomic_sum(out_ptr)"),
            "内核里还有 tl.store": source("atomic_scatter_add.py").replace(
                "    tl.atomic_add(out_ptr + idx, x, mask=mask)",
                "    tl.atomic_add(out_ptr + idx, x, mask=mask)\n    tl.store(x_ptr + offsets, x, mask=mask)"),
            "浮点指针": source("atomic_scatter_add.py").replace(
                "    size: out_ptr = n_vocab\n", "    dtype: out_ptr = f32\n    size: out_ptr = n_vocab\n"),
            "没有声明 size": "".join(line for line in source("atomic_scatter_add.py").splitlines(keepends=True)
                                 if not line.startswith("    size: out_ptr")),
            "读写的指针没有声明不重叠": source("atomic_scatter_add.py").replace(
                "    disjoint: x_ptr idx_ptr out_ptr\n", "    disjoint: x_ptr idx_ptr\n"),
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(text)

    def test_ensures_cannot_read_atomic_written_pointer(self):
        text = self.safety_only().replace(
            "    requires: not mask or (0 <= read(idx_ptr, offsets) and read(idx_ptr, offsets) < n_vocab)\n",
            "    requires: not mask or (0 <= read(idx_ptr, offsets) and read(idx_ptr, offsets) < n_vocab)\n"
            "    ensures: read(out_ptr, 0) == 0\n")
        with self.assertRaises(TritonError):
            verify_triton(text)

    def test_ensures_cannot_use_atomic_result(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    mask = offs < n\n"
                "    x = tl.load(x_ptr + offs, mask=mask)\n"
                "    old = tl.atomic_add(out_ptr + offs, x, mask=mask)\n"
                "    tl.store(x_ptr + offs, old, mask=mask)\n")
        doc = ("    const: BLOCK = 8\n"
               "    size: x_ptr = n\n"
               "    size: out_ptr = n\n"
               "    disjoint: x_ptr out_ptr\n"
               "    ensures: read(x_ptr, offs) == old\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, doc))

    ATOMIC_BODY = ("    pid = tl.program_id(axis=0)\n"
                   "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                   "    mask = offs < n\n"
                   "    x = tl.load(x_ptr + offs, mask=mask)\n"
                   "    old = tl.atomic_add(out_ptr + offs, x, mask=mask)\n"
                   "    tl.store(out_ptr + offs, old, mask=mask)\n")
    ATOMIC_DOC = ("    const: BLOCK = 8\n"
                  "    size: x_ptr = n\n"
                  "    size: out_ptr = n\n"
                  "    disjoint: x_ptr out_ptr\n"
                  "    assumes: n >= 0\n"
                  "    assumes: n <= n_programs0 * 8\n")

    def test_returned_old_value_is_unconstrained(self):
        """原子操作返回的旧值取决于各 lane 的原子操作以什么顺序串行化：验证时按无约束变量处理
        （TensorLean 的做法），规约必须对所有可能的旧值成立。"""
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    mask = offs < n\n"
                "    x = tl.load(x_ptr + offs, mask=mask)\n"
                "    old = tl.atomic_add(out_ptr + offs, x, mask=mask)\n"
                "    tl.store(x_ptr + offs, old, mask=mask)\n")
        doc = self.ATOMIC_DOC + "    ensures: not mask or read(x_ptr, offs) >= 0\n"
        report, _ = verify_triton(kernel(body, doc))
        self.assertEqual(report.status, "FAIL")   # 旧值可以是负数
        doc = self.ATOMIC_DOC + "    ensures: not mask or read(x_ptr, offs) == read(x_ptr, offs)\n"
        self.assertEqual(verify_triton(kernel(body, doc))[0].status, "PASS")

    SAME_ADDRESS = ("    pid = tl.program_id(axis=0)\n"
                    "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                    "    mask = offs < n\n"
                    "    x = tl.load(x_ptr + offs, mask=mask)\n")

    def test_same_kind_atomics_may_hit_the_same_address(self):
        """同种原子操作之间不算冲突：加法可交换，最终结果与串行化顺序无关。"""
        body = self.SAME_ADDRESS + ("    tl.atomic_add(out_ptr, x, mask=mask)\n"
                                    "    tl.atomic_add(out_ptr, x, mask=mask)\n")
        report, program = verify_triton(kernel(body, self.ATOMIC_DOC))
        self.assertEqual(report.status, "PASS")
        self.assertFalse([name for name, _ in program.procedures if "_disjoint_" in name])

    def test_same_kind_atomic_max_may_hit_the_same_address(self):
        body = self.SAME_ADDRESS + ("    tl.atomic_max(out_ptr, x, mask=mask)\n"
                                    "    tl.atomic_max(out_ptr, x, mask=mask)\n")
        report, _ = verify_triton(kernel(body, self.ATOMIC_DOC))
        self.assertEqual(report.status, "PASS")

    def test_atomic_xchg_and_cas_check_memory_safety_only(self):
        """tl.atomic_xchg / tl.atomic_cas：内存安全与数据竞争照常验证，返回的旧值无约束。"""
        for call in ("old = tl.atomic_xchg(out_ptr + offs, x, mask=mask)",
                     "old = tl.atomic_cas(out_ptr + offs, 0, x, mask=mask)"):
            with self.subTest(call):
                body = ("    pid = tl.program_id(axis=0)\n"
                        "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                        "    mask = offs < n\n"
                        "    x = tl.load(x_ptr + offs, mask=mask)\n"
                        f"    {call}\n"
                        "    tl.store(x_ptr + offs, old, mask=mask)\n")
                report, _ = verify_triton(kernel(body, self.ATOMIC_DOC))
                self.assertEqual(report.status, "PASS")

    def test_xchg_and_cas_on_one_address_are_a_race(self):
        """交换、比较交换不可交换：命中同一个地址的两次操作之间要证地址不同。"""
        cases = {
            "两次交换": ("    tl.atomic_xchg(out_ptr, x, mask=mask)\n"
                     "    tl.atomic_xchg(out_ptr, x, mask=mask)\n"),
            "交换与原子加": ("    tl.atomic_xchg(out_ptr, x, mask=mask)\n"
                       "    tl.atomic_add(out_ptr, x, mask=mask)\n"),
            "两次比较交换": ("    tl.atomic_cas(out_ptr, 0, x, mask=mask)\n"
                       "    tl.atomic_cas(out_ptr, 0, x, mask=mask)\n"),
        }
        for name, tail in cases.items():
            with self.subTest(name):
                report, _ = verify_triton(kernel(self.SAME_ADDRESS + tail, self.ATOMIC_DOC))
                self.assertEqual(report.status, "FAIL")
                failed = [r.vc.description for r in report.results if r.status == "invalid"]
                self.assertTrue(any("_disjoint_" in d and "数据竞争检查（写–写）" in d for d in failed))

    def test_different_kind_atomics_on_one_address_are_a_race(self):
        """原子加与原子 max 命中同一个地址：结果取决于顺序，和普通的写–写一样要证地址不同。"""
        body = self.SAME_ADDRESS + ("    tl.atomic_add(out_ptr, x, mask=mask)\n"
                                    "    tl.atomic_max(out_ptr, x, mask=mask)\n")
        report, _ = verify_triton(kernel(body, self.ATOMIC_DOC))
        self.assertEqual(report.status, "FAIL")
        failed = [r.vc.description for r in report.results if r.status == "invalid"]
        self.assertTrue(any("[k_disjoint_1_2]" in d and "数据竞争检查（写–写）" in d for d in failed))

    def test_race_check_label_in_report(self):
        """缺 barrier 的两段内核：读写独立旁条件失败时，报告里写明这是哪一对无序访问的数据竞争检查。"""
        report, _ = verify_triton(source("two_phase_bug.py"))
        failed = [r.vc.description for r in report.results if r.status == "invalid"]
        self.assertTrue(any("数据竞争检查（读–写）" in d for d in failed))

    def test_atomic_max_rejected(self):
        cases = {
            "浮点指针": kernel(self.SAME_ADDRESS + "    tl.atomic_max(out_ptr, x, mask=mask)\n",
                          self.ATOMIC_DOC.replace("    size: out_ptr = n\n",
                                                  "    dtype: out_ptr = f32\n    size: out_ptr = n\n")),
            "atomic_sum 只认原子加": source("atomic_scatter_add.py").replace(
                "tl.atomic_add(out_ptr + idx, x, mask=mask)", "tl.atomic_max(out_ptr + idx, x, mask=mask)"),
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(text)

    def test_atomic_then_plain_store_on_own_address_passes(self):
        # 每个 lane 先原子加、再普通写到自己的地址：不同 lane 之间没有冲突
        report, _ = verify_triton(kernel(self.ATOMIC_BODY, self.ATOMIC_DOC))
        self.assertEqual(report.status, "PASS")

    def test_shifted_plain_store_conflicts_with_atomic(self):
        # 普通写的地址比原子加的地址大 1：别的 lane 的普通写会命中本 lane 的原子加
        body = self.ATOMIC_BODY.replace("tl.store(out_ptr + offs, old, mask=mask)",
                                        "tl.store(out_ptr + offs + 1, old, mask=mask)")
        doc = self.ATOMIC_DOC.replace("    size: out_ptr = n\n", "    size: out_ptr = n + 1\n")
        report, _ = verify_triton(kernel(body, doc))
        self.assertEqual(report.status, "FAIL")
        failed = [r.vc.description for r in report.results if r.status == "invalid"]
        self.assertTrue(any("[k_disjoint_1_2]" in d for d in failed))   # 原子写与普通写
        self.assertTrue(any("[k_indep_2_2]" in d for d in failed))     # 原子读与普通写


class TestTritonBranches(unittest.TestCase):
    DOC = ("    const: BLOCK = 8\n"
           "    size: x_ptr = n\n"
           "    size: out_ptr = n\n"
           "    disjoint: x_ptr out_ptr\n"
           "    assumes: n >= 0\n"
           "    assumes: n <= n_programs0 * 8\n"
           "    ensures: not mask or read(out_ptr, offs) == read(x_ptr, offs)\n")
    HEAD = ("    pid = tl.program_id(axis=0)\n"
            "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "    mask = offs < n\n"
            "    x = tl.load(x_ptr + offs, mask=mask)\n")

    def test_branch_with_assignment_before_any_load_without_requires(self):
        """没有 requires: 行时，分支里有赋值、且前面没有读内存的内核不该被拒收。"""
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    mask = offs < n\n"
                "    if n > 0:\n"
                "        v = 1\n"
                "    else:\n"
                "        v = 0\n"
                "    tl.store(out_ptr + offs, v, mask=mask)\n")
        doc = ("    const: BLOCK = 8\n"
               "    size: out_ptr = n\n"
               "    assumes: n >= 0\n"
               "    assumes: n <= n_programs0 * 8\n")
        self.assertEqual(verify_triton(kernel(body, doc))[0].status, "PASS")

    def test_both_branches_write(self):
        body = self.HEAD + ("    if n > 0:\n"
                            "        tl.store(out_ptr + offs, x, mask=mask)\n"
                            "    else:\n"
                            "        tl.store(out_ptr + offs, 0, mask=mask)\n")
        report, program = verify_triton(kernel(body, self.DOC))
        self.assertEqual(report.status, "PASS")
        self.assertEqual([name for name, _ in program.procedures],
                         ["k_lane", "k_disjoint_1", "k_disjoint_1_2", "k_disjoint_2_1",
                          "k_disjoint_2", "k_cover_1",
                          "k_indep_1_1", "k_indep_1_2", "k_indep_2_1", "k_indep_2_2"])

    FIRST_ONLY = ("    ensures: pid != 0 or not mask or read(out_ptr, offs) == read(x_ptr, offs)\n")

    def test_write_only_in_first_program_fails_coverage(self):
        body = self.HEAD + ("    if pid == 0:\n"
                            "        tl.store(out_ptr + offs, x, mask=mask)\n")
        report, _ = verify_triton(kernel(body, self.DOC.replace(
            "    ensures: not mask or read(out_ptr, offs) == read(x_ptr, offs)\n", self.FIRST_ONLY)))
        self.assertEqual(report.status, "FAIL")
        failed = [r.vc.description for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[k_cover_1]", failed[0])

    def test_write_only_in_first_program_passes_when_it_covers_everything(self):
        body = self.HEAD + ("    if pid == 0:\n"
                            "        tl.store(out_ptr + offs, x, mask=mask)\n")
        # 一个程序就够：n <= 8，且启动的程序数足以覆盖 n
        doc = self.DOC.replace(
            "    ensures: not mask or read(out_ptr, offs) == read(x_ptr, offs)\n",
            self.FIRST_ONLY + "    assumes: n <= 8\n")
        report, _ = verify_triton(kernel(body, doc))
        self.assertEqual(report.status, "PASS")

    def test_tile_dependent_branch(self):
        body = self.HEAD + ("    if x > 0:\n"
                            "        tl.store(out_ptr + offs, x, mask=mask)\n"
                            "    else:\n"
                            "        tl.store(out_ptr + offs, 0, mask=mask)\n")
        doc = self.DOC.replace(
            "    ensures: not mask or read(out_ptr, offs) == read(x_ptr, offs)\n",
            "    ensures: not mask or (read(x_ptr, offs) > 0 and read(out_ptr, offs) == read(x_ptr, offs))"
            " or (read(x_ptr, offs) <= 0 and read(out_ptr, offs) == 0)\n")
        report, _ = verify_triton(kernel(body, doc))
        self.assertEqual(report.status, "PASS")

    def test_two_stores_on_one_path(self):
        """同一条路径上对同一个地址写两次：同一个 lane 按程序顺序写，结果与写一次相同。"""
        body = self.HEAD + ("    if n > 0:\n"
                            "        tl.store(out_ptr + offs, x, mask=mask)\n"
                            "        tl.store(out_ptr + offs, x, mask=mask)\n")
        report, _ = verify_triton(kernel(body, self.DOC))
        self.assertEqual(report.status, "PASS")

    def test_too_many_branches_rejected(self):
        body = self.HEAD + "".join(f"    if n > {i}:\n        x = x + 1\n" for i in range(5))
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, self.DOC))

    def test_requires_cannot_use_variable_from_a_branch(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                "    if n > 0:\n"
                "        y = 1\n"
                "    else:\n"
                "        y = 2\n"
                "    tl.store(out_ptr + offs, y)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, "    const: BLOCK = 8\n    requires: y == 1\n"))


class TestBarrier(unittest.TestCase):
    """tl.debug_barrier：分段验证与 barrier: 不变式的抬升。"""

    INV = "    barrier: not mask or read(s_ptr, offsets) == old_read(x_ptr, offsets)\n"
    NEIGHBOR = "y = tl.load(s_ptr + pid * BLOCK + (lane + 1) % BLOCK, mask=mask)"
    BARRIER = next(line for line in source("two_phase.py").splitlines(keepends=True)
                   if "tl.debug_barrier()" in line)

    def invalid(self, text):
        report, _ = verify_triton(text)
        return report, [r for r in report.results if r.status == "invalid"]

    def test_two_phase_example_passes(self):
        report, program = verify_triton(source("two_phase.py"))
        self.assertEqual(report.status, "PASS")
        names = [name for name, _ in program.procedures]
        # 第一段对 s_ptr 的写入与第二段对 s_ptr 的读取隔着 barrier：同一个程序里的 lane 有先后，
        # 但不同程序的 lane 之间没有，所以这一对（indep_2_1）仍然要证地址不同；第一段单独证一遍
        # 块内覆盖性（抬升不变式用），并有一个抬升过程
        self.assertEqual([n for n in names if "_indep_" in n],
                         ["two_phase_kernel_indep_1_1", "two_phase_kernel_indep_1_2",
                          "two_phase_kernel_indep_2_1", "two_phase_kernel_indep_2_2"])
        self.assertIn("two_phase_kernel_seg0_blockcover_1", names)
        self.assertIn("two_phase_kernel_barrier0", names)

    def test_missing_barrier_is_caught_by_independence(self):
        report, failed = self.invalid(source("two_phase_bug.py"))
        self.assertEqual(report.status, "FAIL")
        self.assertIn("two_phase_kernel_indep_2_1", {r.vc.description.split("]")[0][1:] for r in failed})

    def test_wrong_barrier_invariant_is_rejected(self):
        text = source("two_phase.py").replace(
            self.INV, "    barrier: not mask or read(s_ptr, offsets) == old_read(x_ptr, offsets) + 1\n")
        report, failed = self.invalid(text)
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "assert")
        self.assertIn("barrier: 不变式不成立", failed[0].vc.description)

    def test_reading_the_wrong_slot_after_the_barrier_fails(self):
        text = source("two_phase.py").replace(self.NEIGHBOR, "y = tl.load(s_ptr + offsets, mask=mask)")
        report, failed = self.invalid(text)
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(len(failed), 1)
        self.assertIn("[two_phase_kernel_lane]", failed[0].vc.description)

    def test_barrier_does_not_order_different_programs(self):
        """tl.debug_barrier() 只同步同一个程序（block）里的 lane：第二段读别的程序写的地址，
        验证器按跨程序的读写冲突拒收。"""
        text = source("two_phase.py").replace(
            self.NEIGHBOR, "y = tl.load(s_ptr + (1 - pid) * BLOCK + lane, mask=mask)")
        report, failed = self.invalid(text)
        self.assertEqual(report.status, "FAIL")
        self.assertIn("two_phase_kernel_indep_2_1",
                      {r.vc.description.split("]")[0][1:] for r in failed})

    def test_barrier_line_is_part_of_the_spec(self):
        """barrier: 是人给的内存事实，agent 不能改：改了规约 hash 就变，lock 直接拒收。"""
        text = source("two_phase.py")
        report, _ = verify_triton(text)
        weakened = text.replace(self.INV, "    barrier: not mask or read(s_ptr, offsets) == read(x_ptr, offsets)\n")
        other, _ = verify_triton(weakened)
        self.assertNotEqual(report.spec_version, other.spec_version)
        with self.assertRaises(SpecLockError):
            verify_triton(weakened, lock=report.spec_version)

    def test_barrier_needs_lane_independent_control_flow(self):
        """分支或循环里的 barrier 要求分支条件、循环次数与 lane 无关，也不依赖读进来的值：
        同一个程序的所有 lane 走过的 barrier 序列必须相同。"""
        cases = {
            "分支条件随 lane 变": source("two_phase.py").replace(
                self.BARRIER, "    if mask:\n        tl.debug_barrier()\n"),
            "分支条件依赖读进来的值": source("two_phase.py").replace(
                self.BARRIER, "    if x > 0:\n        tl.debug_barrier()\n"),
            "循环次数随 lane 变": source("two_phase.py").replace(
                self.BARRIER, "    for k in range(lane + 1):\n        tl.debug_barrier()\n").replace(
                self.INV, self.INV + "    invariant: 0 <= k and k <= lane + 1\n"),
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(text)

    def test_barrier_in_a_lane_independent_branch(self):
        """branch_barrier：barrier 在与 lane 无关的 if 分支里。走了分支的 lane 一起过 barrier，
        读得到邻居写的那一格；没走分支的 lane 不过 barrier，只读得到自己写的那一格。"""
        report, program = verify_triton(source("branch_barrier.py"))
        self.assertEqual(report.status, "PASS")
        g = program.graphs["branch_barrier_kernel"]
        self.assertEqual(g.path_barriers, [[0], []])   # 第一条路径过 barrier，第二条不过
        then_path, else_path = g.events[:4], g.events[4:]
        self.assertEqual([e.phase for e in then_path], [0, 0, 1, 1])
        self.assertEqual([e.phase for e in else_path], [0, 0, 0, 0])
        # 同一个程序里，走了分支的 lane：barrier 之前的写入先于之后的读取；两条路径之间没有边
        self.assertTrue(g.happens_before(then_path[1], then_path[2], PROGRAM))
        self.assertTrue(g.unordered(then_path[1], then_path[1], PROGRAM))
        self.assertTrue(g.unordered(then_path[1], else_path[2], PROGRAM))
        self.assertTrue(g.unordered(then_path[1], then_path[2], DEVICE))

    def test_missing_barrier_in_the_other_branch_is_caught(self):
        """else 分支里没有 barrier，却去读邻居写的那一格：被同一程序内的读写独立旁条件拒收。"""
        text = source("branch_barrier.py").replace(
            "        y = tl.load(s_ptr + offsets, mask=mask)\n",
            "        y = tl.load(s_ptr + pid * BLOCK + (lane + 1) % BLOCK, mask=mask)\n")
        report, failed = self.invalid(text)
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("_indep_" in r.vc.description for r in failed))

    def test_barrier_in_a_loop(self):
        """loop_barrier：循环体里每轮一次 barrier，值在同一个程序的 lane 之间逐轮轮转。"""
        report, program = verify_triton(source("loop_barrier.py"))
        self.assertEqual(report.status, "PASS")
        self.assertIn("loop_barrier_kernel_barrier0", [name for name, _ in program.procedures])

    def test_one_barrier_line_per_barrier(self):
        for name, text in {
            "少一行": source("two_phase.py").replace(self.INV, ""),
            "多一行": source("two_phase.py").replace(self.INV, self.INV + "    barrier: true\n"),
            "没有 barrier 却写了": source("two_phase_bug.py").replace(
                "    ensures:", self.INV + "    ensures:"),
        }.items():
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(text)

    def test_invariant_must_read_what_the_lane_wrote(self):
        cases = {
            "引用读进来的值": "    barrier: not mask or read(s_ptr, offsets) == x\n",
            "读邻居的地址": "    barrier: not mask or read(s_ptr, offsets + 1) == old_read(x_ptr, offsets + 1)\n",
            "不是 tile 变量": "    barrier: not mask or read(s_ptr, 0) == old_read(x_ptr, 0)\n",
        }
        for name, inv in cases.items():
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(source("two_phase.py").replace(self.INV, inv))

    def with_counter(self, extra=""):
        """two_phase 多一个计数器指针 cnt_ptr：barrier 之前所有 lane 都往 cnt_ptr 上原子加。"""
        text = source("two_phase.py")
        text = text.replace("def two_phase_kernel(x_ptr, s_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):",
                            "def two_phase_kernel(x_ptr, s_ptr, out_ptr, cnt_ptr, n_elements, BLOCK: tl.constexpr):")
        text = text.replace("    size: out_ptr = n_elements\n",
                            "    size: out_ptr = n_elements\n    size: cnt_ptr = 1\n")
        text = text.replace("    disjoint: x_ptr s_ptr out_ptr\n", "    disjoint: x_ptr s_ptr out_ptr cnt_ptr\n")
        text = text.replace(self.BARRIER, "    tl.atomic_add(cnt_ptr, 1)\n" + self.BARRIER)
        return text.replace("    ensures:", extra + "    ensures:")

    def test_atomic_add_with_barrier_checks_memory_safety(self):
        """带 barrier 的内核里可以用 tl.atomic_add：只查内存安全与数据竞争，不给功能规约。
        不同程序的 lane 往同一个地址原子加不算冲突。"""
        report, _ = verify_triton(self.with_counter())
        self.assertEqual(report.status, "PASS")

    def test_atomic_sum_with_barrier_is_rejected(self):
        text = self.with_counter("    ensures: read(cnt_ptr, 0) == old_read(cnt_ptr, 0)"
                                 " + atomic_sum(cnt_ptr, 0)\n")
        with self.assertRaises(TritonError):
            verify_triton(text)

    def test_barrier_with_reversed_lane_order(self):
        """写入偏移不是"程序号 * 块长 + lane"的形式（lane 反过来排）也能抬升。"""
        text = source("two_phase.py").replace(
            "    offsets = pid * BLOCK + lane\n", "    offsets = pid * BLOCK + (BLOCK - 1 - lane)\n")
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "PASS")

    def test_barrier_with_two_dimensional_grid(self):
        """二维 grid：抬升逐个 (lane0, lane1) 展开，每个程序写的是自己的那块 2x2 tile。"""
        text = """import triton
import triton.language as tl


@triton.jit
def shift2d_kernel(x_ptr, s_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    \"\"\"triton-fv
    const: BLOCK_M = 2
    const: BLOCK_N = 2
    size: x_ptr = 16
    size: s_ptr = 16
    size: out_ptr = 16
    disjoint: x_ptr s_ptr out_ptr
    assumes: M >= 0 and N >= 0
    assumes: M <= n_programs0 * 2 and N <= n_programs1 * 2
    assumes: M <= 4 and N <= 4
    covers: s_ptr = m * 4 + n where 0 <= m and m < M and 0 <= n and n < N
    covers: out_ptr = m * 4 + n where 0 <= m and m < M and 0 <= n and n < N
    tiles: m = offs_m, n = offs_n
    barrier: not mask or read(s_ptr, offs_m * 4 + offs_n) == old_read(x_ptr, offs_m * 4 + offs_n)
    ensures: not (mask and mask2) or read(out_ptr, offs_m * 4 + offs_n) == old_read(x_ptr, offs_m2 * 4 + offs_n)
    \"\"\"
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    mask = (offs_m < M) and (offs_n < N)
    x = tl.load(x_ptr + offs_m * 4 + offs_n, mask=mask)
    tl.store(s_ptr + offs_m * 4 + offs_n, x, mask=mask)
    tl.debug_barrier()
    offs_m2 = pid_m * BLOCK_M + (tl.arange(0, BLOCK_M)[:, None] + 1) % BLOCK_M
    mask2 = (offs_m2 < M) and (offs_n < N)
    y = tl.load(s_ptr + offs_m2 * 4 + offs_n, mask=mask2)   # 读同一程序里下一行的 lane 写的那一格
    tl.store(out_ptr + offs_m * 4 + offs_n, y, mask=mask)
"""
        report, program = verify_triton(text)
        self.assertEqual(report.status, "PASS")
        self.assertIn("shift2d_kernel_barrier0", [name for name, _ in program.procedures])


class TestTritonBuiltins(unittest.TestCase):
    """新增的内建：数学函数与 tl.dot（未解释函数）、tl.abs、tl.zeros、tl.trans、
    (表达式)[None, :] 补维、constexpr 作 range 的步长。"""

    BODY = ("    pid = tl.program_id(axis=0)\n"
            "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "    mask = offs < n\n")
    DOC = ("    const: BLOCK = 8\n"
           "    size: x_ptr = n\n"
           "    size: out_ptr = n\n"
           "    disjoint: x_ptr out_ptr\n"
           "    assumes: n >= 0\n"
           "    assumes: n <= n_programs0 * 8\n")

    def test_math_functions_example(self):
        report, program = verify_triton(source("exp_f32.py"))
        self.assertEqual(report.status, "PASS")
        self.assertTrue(any("未解释函数" in note for note in program.notes))

    def test_math_function_result_is_not_verified(self):
        """数学函数没有公理：把它的结果写进规约里证不出来。"""
        text = source("exp_f32.py").replace(
            "tl.store(out_ptr + offsets, x * 2.0, mask=mask)",
            "tl.store(out_ptr + offsets, tl.exp(x), mask=mask)").replace(
            "    tl.store(z_ptr + offsets, z, mask=mask)\n", "")
        self.assertEqual(verify_triton(text)[0].status, "FAIL")

    def test_gemm_dot_checks_memory_safety_only(self):
        report, program = verify_triton(source("gemm_dot.py"))
        self.assertEqual(report.status, "PASS")
        self.assertTrue(any("tl.dot" in note for note in program.notes))
        # 给累加结果加一条数值规约：证不出来（tl.dot 按未解释函数建模）
        text = source("gemm_dot.py").replace(
            "    invariant: k >= 0 and k <= K and k % 4 == 0\n",
            "    invariant: k >= 0 and k <= K and k % 4 == 0\n"
            "    ensures: read(c_ptr, rows * 4 + cols) == read(a_ptr, rows * 4)\n")
        self.assertEqual(verify_triton(text)[0].status, "FAIL")

    def test_dot_tf32_note(self):
        """tl.dot 默认按 TF32 计算：备注里要提醒；allow_tf32=False 时不提醒。"""
        text = source("gemm_dot.py")
        report, program = verify_triton(text)
        self.assertEqual(report.status, "PASS")
        self.assertTrue(any("TF32" in note for note in program.notes))
        for off in ("tl.dot(a, b, allow_tf32=False)", 'tl.dot(a, b, input_precision="ieee")'):
            report, program = verify_triton(text.replace("tl.dot(a, b)", off))
            self.assertEqual(report.status, "PASS", off)
            self.assertFalse(any("TF32" in note for note in program.notes), off)
        with self.assertRaises(TritonError):
            verify_triton(text.replace("tl.dot(a, b)", "tl.dot(a, b, allow_tf32=1)"))

    def test_tile_trans(self):
        self.assertEqual(verify_triton(source("tile_trans.py"))[0].status, "PASS")
        # 转置后写到转置的地址上：等于原样拷贝，规约不成立
        text = source("tile_trans.py").replace(
            "tl.store(out_ptr + rows * 4 + cols, tl.trans(x))",
            "tl.store(out_ptr + cols * 4 + rows, tl.trans(x))")
        self.assertEqual(verify_triton(text)[0].status, "FAIL")

    def test_abs_int(self):
        text = kernel(self.BODY +
                      "    x = tl.load(x_ptr + offs, mask=mask)\n"
                      "    tl.store(out_ptr + offs, tl.abs(x), mask=mask)\n",
                      self.DOC + "    ensures: not mask or read(out_ptr, offs) >= 0\n")
        self.assertEqual(verify_triton(text)[0].status, "PASS")

    def test_zeros(self):
        text = kernel(self.BODY +
                      "    z = tl.zeros((BLOCK,), tl.int32)\n"
                      "    tl.store(out_ptr + offs, z + 1, mask=mask)\n",
                      self.DOC + "    ensures: not mask or read(out_ptr, offs) == 1\n")
        self.assertEqual(verify_triton(text)[0].status, "PASS")

    def test_subscript_on_an_expression(self):
        """(pid * BLOCK_M + tl.arange(0, BLOCK_M))[:, None]：补维的对象是一维表达式。"""
        body = ADD2D_BODY.replace(
            "offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]",
            "offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M))[:, None]")
        self.assertEqual(verify_triton(kernel2d(body, ADD2D_DOC))[0].status, "PASS")

    def test_constexpr_loop_step(self):
        text = kernel("    pid = tl.program_id(axis=0)\n"
                      "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                      "    s = 0\n"
                      "    for k in range(0, n, BLOCK):\n"
                      "        s = s + 1\n"
                      "    tl.store(out_ptr + offs, s, mask=offs < n)\n",
                      self.DOC + "    assumes: n % 8 == 0\n"
                      "    invariant: 0 <= k and k <= n and k % 8 == 0 and s == k // 8\n"
                      "    ensures: not (offs < n) or read(out_ptr, offs) == n // 8\n")
        self.assertEqual(verify_triton(text)[0].status, "PASS")

    def test_cumsum_sort_flip_check_memory_safety_only(self):
        """tl.cumsum / tl.sort / tl.flip：结果按未解释函数建模，只验证内存安全、竞争与覆盖性。"""
        for call in ("y = tl.cumsum(x, axis=0)", "y = tl.sort(x)", "y = tl.flip(x)"):
            with self.subTest(call):
                body = (self.BODY + "    x = tl.load(x_ptr + offs, mask=mask)\n"
                        f"    {call}\n"
                        "    tl.store(out_ptr + offs, y, mask=mask)\n")
                report, program = verify_triton(kernel(body, self.DOC))
                self.assertEqual(report.status, "PASS")
                self.assertTrue(any("tl.cumsum" in note for note in program.notes))

    def test_cumsum_result_is_not_verified(self):
        """未解释函数没有公理：把 cumsum 的结果写进规约里证不出来。"""
        body = (self.BODY + "    x = tl.load(x_ptr + offs, mask=mask)\n"
                "    y = tl.cumsum(x, axis=0)\n"
                "    tl.store(out_ptr + offs, y, mask=mask)\n")
        doc = self.DOC + "    ensures: not mask or read(out_ptr, offs) == read(x_ptr, offs)\n"
        self.assertEqual(verify_triton(kernel(body, doc))[0].status, "FAIL")

    def test_rejected(self):
        cases = {
            "数学函数喂 int 变量": kernel(
                self.BODY + "    x = tl.load(x_ptr + offs, mask=mask)\n"
                            "    tl.store(out_ptr + offs, tl.exp(x), mask=mask)\n", self.DOC),
            "tl.zeros 的 dtype 不支持": kernel(
                self.BODY + "    tl.store(out_ptr + offs, tl.zeros((BLOCK,), tl.float16), mask=mask)\n",
                self.DOC),
            "tl.reshape 改变形状": kernel(
                self.BODY + "    x = tl.load(x_ptr + offs, mask=mask)\n"
                            "    tl.store(out_ptr + offs, tl.reshape(x, (2, 4)), mask=mask)\n", self.DOC),
            "tl.dot 一维": kernel(
                self.BODY + "    x = tl.load(x_ptr + offs, mask=mask)\n"
                            "    tl.store(out_ptr + offs, tl.dot(x, x), mask=mask)\n", self.DOC),
            "tl.dot 形状对不上": kernel2d(
                ADD2D_BODY.replace(
                    "    tl.store(out_ptr + offs_m * 8 + offs_n, x, mask=mask)\n",
                    "    a = tl.load(x_ptr + offs_n)\n"
                    "    tl.store(out_ptr + offs_m * 8 + offs_n, tl.dot(a, a), mask=mask)\n"),
                ADD2D_DOC),
            "tl.trans 的参数不是直接读进来的": kernel2d(
                ADD2D_BODY.replace("offs_n, x, mask=mask)", "offs_n, tl.trans(x + 1), mask=mask)"),
                ADD2D_DOC),
            "tl.trans 带掩码": kernel2d(
                ADD2D_BODY.replace("offs_n, x, mask=mask)", "offs_n, tl.trans(x), mask=mask)"),
                ADD2D_DOC),
            "下标用在 tile 变量上": kernel2d(
                ADD2D_BODY.replace("offs_n, x, mask=mask)", "offs_n, x[:, None], mask=mask)"),
                ADD2D_DOC),
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(TritonError):
                verify_triton(text)


class TestTritonRejects(unittest.TestCase):
    def test_loop_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    for i in range(4):\n"
                "        x_ptr = x_ptr + 1\n"
                "    tl.store(out_ptr + offs, n)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))

    def test_division_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    v = n / 2\n"
                "    tl.store(out_ptr + offs, v)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))

    def test_missing_const_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    tl.store(out_ptr + offs, n)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body, doc=""))

    def test_two_stores_to_the_same_pointer(self):
        """同一个指针写两次：两次写入的偏移不重叠时通过；写同一个地址时被不重叠旁条件拒收。"""
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    x = tl.load(x_ptr + offs)\n"
                "    tl.store(out_ptr + offs, x)\n"
                "    tl.store(out_ptr + offs + BLOCK, x)\n")
        doc = ("    const: BLOCK = 8\n"
               "    size: x_ptr = 8\n"
               "    size: out_ptr = 16\n"
               "    disjoint: x_ptr out_ptr\n"
               "    assumes: n_programs0 == 1\n")
        report, program = verify_triton(kernel(body, doc))
        self.assertEqual(report.status, "PASS")
        self.assertIn("k_disjoint_1_2", [name for name, _ in program.procedures])
        # 第二次写到"下一个 lane 的地址"上：lane a 的第二次写命中 lane (a + 1) 的第一次写
        bad = kernel(body.replace("tl.store(out_ptr + offs + BLOCK, x)",
                                  "tl.store(out_ptr + (offs + 1) % BLOCK, x)"), doc)
        report, _ = verify_triton(bad)
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("k_disjoint_1_2" in r.vc.description
                            for r in report.results if r.status == "invalid"))

    def test_rope_example(self):
        """每个 lane 处理一对元素 (col, col + HALF)，同一个指针写两次。"""
        report, program = verify_triton(source("rope.py"))
        self.assertEqual(report.status, "PASS")
        self.assertIn("rope_kernel_disjoint_1_2", [name for name, _ in program.procedures])

    def test_missing_arange_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    tl.store(out_ptr + pid, n)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))

    def test_unknown_function_rejected(self):
        body = ("    pid = tl.program_id(axis=0)\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    v = tl.exp(n)\n"
                "    tl.store(out_ptr + offs, v)\n")
        with self.assertRaises(TritonError):
            verify_triton(kernel(body))


if __name__ == "__main__":
    unittest.main()
