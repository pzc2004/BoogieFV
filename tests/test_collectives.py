"""集合通信算子当契约（collective: / ranks:）：host 侧在两个内核启动之间调用的 NCCL 算子。

每个 rank 按 launch: 跑同样的序列；算子之后，缓冲区在每个 rank 上等于各 rank 算子前的值按契约
归约，算子之前那个内核的 ensures 对每个 rank 都成立，经算子带给之后的内核。
"""
import unittest

from boogiefv.triton import TritonError, translate_triton, verify_triton

HEAD = "import triton\nimport triton.language as tl\n\n\n"


def module(*lines):
    return '"""triton-fv\n' + "".join(line + "\n" for line in lines) + '"""\n' + HEAD


def kernel(name, params, doc, body):
    return (f"@triton.jit\ndef {name}({', '.join(params)}):\n"
            f'    """triton-fv\n{doc}    """\n{body}\n\n\n')


def failed(report):
    return [(r.status, r.vc.description) for r in report.results if r.status != "valid"]


FILL = kernel("fill", ["buf_ptr", "n", "BLOCK: tl.constexpr"],
              "    const: BLOCK = 4\n    size: buf_ptr = 4\n    ensures: read(buf_ptr, offs) == 1\n",
              "    offs = tl.arange(0, BLOCK)\n    tl.store(buf_ptr + offs, 1)\n")
RAMP = kernel("ramp", ["buf_ptr", "n", "BLOCK: tl.constexpr"],
              "    const: BLOCK = 4\n    size: buf_ptr = 4\n    ensures: read(buf_ptr, offs) == offs + 1\n",
              "    offs = tl.arange(0, BLOCK)\n    tl.store(buf_ptr + offs, offs + 1)\n")
COPY = kernel("copy", ["buf_ptr", "out_ptr", "n", "BLOCK: tl.constexpr"],
              "    const: BLOCK = 4\n    size: buf_ptr = 4\n    size: out_ptr = 4\n"
              "    disjoint: buf_ptr out_ptr\n    ensures: read(out_ptr, offs) == {goal}\n",
              "    offs = tl.arange(0, BLOCK)\n    v = tl.load(buf_ptr + offs)\n"
              "    tl.store(out_ptr + offs, v)\n")


def run(mod, *kernels):
    return verify_triton(mod + "".join(kernels))


class TestAllReduce(unittest.TestCase):
    def test_sum_of_ones_is_the_number_of_ranks(self):
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar; copy")
        report, program = run(mod, FILL, COPY.format(goal="n_ranks"))
        self.assertEqual(report.status, "PASS", failed(report))
        self.assertTrue(any("集合通信 ar" in note for note in program.notes))

    def test_wrong_consumer_fails(self):
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar; copy")
        report, _ = run(mod, FILL, COPY.format(goal="n_ranks + 1"))
        self.assertEqual(report.status, "FAIL")

    def test_without_the_collective_the_postcondition_is_unprovable(self):
        # 同样的两个内核，中间没有算子：copy 读到的 buf_ptr 是任意的
        report, _ = run(module("launch: fill; copy"), FILL, COPY.format(goal="1"))
        self.assertEqual(report.status, "FAIL")

    def test_ranks_is_an_upper_bound(self):
        # 1 到上界之间的任何 rank 数都要成立：rank 数不超过 2 时和不超过 2；不超过 4 时可能到 4
        mod2 = module("ranks: 2", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar; copy")
        bounded = COPY.format(goal="1").replace("ensures: read(out_ptr, offs) == 1",
                                                "ensures: read(out_ptr, offs) <= 2")
        report, _ = run(mod2, FILL, bounded)
        self.assertEqual(report.status, "PASS", failed(report))
        mod4 = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar; copy")
        report, _ = run(mod4, FILL, bounded)
        self.assertEqual(report.status, "FAIL")

    def test_max_and_min(self):
        for op in ("max", "min"):
            with self.subTest(op):
                mod = module("ranks: 4", f"collective: ar all_reduce(buf_ptr, {op})", "launch: ramp; ar; copy")
                report, _ = run(mod, RAMP, COPY.format(goal="offs + 1"))
                self.assertEqual(report.status, "PASS", failed(report))
                report, _ = run(mod, RAMP, COPY.format(goal="4"))
                self.assertEqual(report.status, "FAIL")

    def test_sum_uses_the_postcondition_of_the_previous_kernel(self):
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: ramp; ar; copy")
        report, _ = run(mod, RAMP, COPY.format(goal="n_ranks * (offs + 1)"))
        self.assertEqual(report.status, "PASS", failed(report))

    def test_buffer_rewritten_after_the_collective(self):
        # 算子之后又有内核写了 buf_ptr：契约对 copy 不再成立
        touch = kernel("touch", ["buf_ptr", "n", "BLOCK: tl.constexpr"],
                       "    const: BLOCK = 4\n    size: buf_ptr = 4\n",
                       "    offs = tl.arange(0, BLOCK)\n    tl.store(buf_ptr + offs, 5)\n")
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar; touch; copy")
        report, _ = run(mod, FILL, touch, COPY.format(goal="n_ranks"))
        self.assertEqual(report.status, "FAIL")

    def test_two_collectives_in_a_row(self):
        copy = COPY.format(goal="n_ranks")
        copy2 = kernel("copy2", ["out_ptr", "dst_ptr", "n", "BLOCK: tl.constexpr"],
                       "    const: BLOCK = 4\n    size: out_ptr = 4\n    size: dst_ptr = 4\n"
                       "    disjoint: out_ptr dst_ptr\n    ensures: read(dst_ptr, offs) == n_ranks * n_ranks\n",
                       "    offs = tl.arange(0, BLOCK)\n    v = tl.load(out_ptr + offs)\n"
                       "    tl.store(dst_ptr + offs, v)\n")
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)",
                     "collective: ar2 all_reduce(out_ptr, add)", "launch: fill; ar; copy; ar2; copy2")
        report, _ = run(mod, FILL, copy, copy2)
        self.assertEqual(report.status, "PASS", failed(report))


class TestOtherCollectives(unittest.TestCase):
    def test_broadcast(self):
        for root in (0, 3):
            with self.subTest(root):
                mod = module("ranks: 4", f"collective: bc broadcast(buf_ptr, {root})", "launch: fill; bc; copy")
                report, _ = run(mod, FILL, COPY.format(goal="1"))
                self.assertEqual(report.status, "PASS", failed(report))

    def test_all_gather(self):
        fill = kernel("fill", ["in_ptr", "n", "BLOCK: tl.constexpr"],
                      "    const: BLOCK = 4\n    size: in_ptr = 4\n    ensures: read(in_ptr, offs) == offs\n",
                      "    offs = tl.arange(0, BLOCK)\n    tl.store(in_ptr + offs, offs)\n")
        gather = kernel("gather", ["in_ptr", "out_ptr", "dst_ptr", "n", "BLOCK: tl.constexpr"],
                        "    const: BLOCK = 16\n    size: in_ptr = 4\n    size: out_ptr = 16\n    size: dst_ptr = 16\n"
                        "    disjoint: in_ptr out_ptr\n    disjoint: in_ptr dst_ptr\n    disjoint: out_ptr dst_ptr\n"
                        "    ensures: offs >= n_ranks * 4 or read(dst_ptr, offs) == offs % 4\n",
                        "    offs = tl.arange(0, BLOCK)\n    v = tl.load(out_ptr + offs)\n"
                        "    tl.store(dst_ptr + offs, v)\n")
        mod = module("ranks: 4", "collective: ag all_gather(in_ptr, out_ptr)", "launch: fill; ag; gather")
        report, _ = run(mod, fill, gather)
        self.assertEqual(report.status, "PASS", failed(report))
        report, _ = run(mod, fill, gather.replace("offs % 4", "offs % 5"))
        self.assertEqual(report.status, "FAIL")

    def test_reduce_scatter(self):
        ones = kernel("ones", ["in_ptr", "n", "BLOCK: tl.constexpr"],
                      "    const: BLOCK = 16\n    size: in_ptr = 16\n    ensures: read(in_ptr, offs) == 1\n",
                      "    offs = tl.arange(0, BLOCK)\n    tl.store(in_ptr + offs, 1)\n")
        scatter = kernel("scatter", ["in_ptr", "out_ptr", "dst_ptr", "n", "BLOCK: tl.constexpr"],
                         "    const: BLOCK = 4\n    size: in_ptr = 16\n    size: out_ptr = 4\n    size: dst_ptr = 4\n"
                         "    disjoint: in_ptr out_ptr\n    disjoint: in_ptr dst_ptr\n    disjoint: out_ptr dst_ptr\n"
                         "    ensures: read(dst_ptr, offs) == 4\n",
                         "    offs = tl.arange(0, BLOCK)\n    v = tl.load(out_ptr + offs)\n"
                         "    tl.store(dst_ptr + offs, v)\n")
        mod = module("ranks: 4", "collective: rs reduce_scatter(in_ptr, out_ptr, add)", "launch: ones; rs; scatter")
        report, _ = run(mod, ones, scatter)
        self.assertEqual(report.status, "PASS", failed(report))
        report, _ = run(mod, ones, scatter.replace("== 4", "== 3"))
        self.assertEqual(report.status, "FAIL")


class TestCollectivesRejected(unittest.TestCase):
    def rejected(self, mod, *kernels, expect=None):
        with self.assertRaises(TritonError) as caught:
            translate_triton(mod + "".join(kernels))
        if expect:
            self.assertIn(expect, str(caught.exception))

    def test_spec_lines(self):
        base = ["ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar; copy"]
        cases = {
            "没有 ranks:": (module(*base[1:]), "ranks"),
            "rank 数超过上界": (module("ranks: 9", *base[1:]), "ranks"),
            "不认识的种类": (module("ranks: 4", "collective: ar scatter(buf_ptr, add)", *base[2:]), "种类"),
            "归约运算不对": (module("ranks: 4", "collective: ar all_reduce(buf_ptr, mul)", *base[2:]), "归约运算"),
            "参数个数不对": (module("ranks: 4", "collective: ar all_reduce(buf_ptr)", *base[2:]), "需要写成"),
            "算子没出现在 launch:": (module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; copy"), "没有出现"),
            "launch: 里的名字不存在": (module("ranks: 4", *base[1:2], "launch: fill; ar; copy; nope"), "没有定义"),
            "算子之前有多个内核": (module("ranks: 4", *base[1:2], "launch: fill ramp; ar; copy"), "只能有一个内核"),
            "一个阶段里两个算子": (module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)",
                                     "collective: ar2 all_reduce(buf_ptr, add)", "launch: fill; ar ar2; copy"), "至多一个"),
            "root 超出上界": (module("ranks: 2", "collective: bc broadcast(buf_ptr, 3)", "launch: fill; bc; copy"), "root"),
            "输入输出是同一个缓冲区": (module("ranks: 4", "collective: ag all_gather(buf_ptr, buf_ptr)", "launch: fill; ag; copy"), "同一个缓冲区"),
        }
        for name, (mod, expect) in cases.items():
            with self.subTest(name):
                kernels = [FILL, RAMP, COPY.format(goal="1")] if name == "算子之前有多个内核" \
                    else [FILL, COPY.format(goal="1")]
                self.rejected(mod, *kernels, expect=expect)

    def test_buffer_type_differs_between_the_kernels(self):
        fill = FILL.replace("    size: buf_ptr = 4\n", "    dtype: buf_ptr = f32\n    size: buf_ptr = 4\n")
        fill = fill.replace("tl.store(buf_ptr + offs, 1)", "tl.store(buf_ptr + offs, 1.0)")
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar; copy")
        self.rejected(mod, fill, COPY.format(goal="1"), expect="类型不一致")

    def test_n_ranks_without_ranks(self):
        self.rejected(module("launch: fill; copy"), FILL, COPY.format(goal="n_ranks"), expect="ranks:")

    def test_consumer_lacks_a_parameter_of_the_producer(self):
        fill = FILL.replace("ensures: read(buf_ptr, offs) == 1", "ensures: read(buf_ptr, offs) == n")
        copy = COPY.format(goal="n_ranks").replace("def copy(buf_ptr, out_ptr, n, BLOCK: tl.constexpr)",
                                                  "def copy(buf_ptr, out_ptr, BLOCK: tl.constexpr)")
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar; copy")
        self.rejected(mod, fill, copy, expect="没有同名参数")

    def test_postcondition_of_the_producer_cannot_be_carried(self):
        # 后条件引用了从内存读出来的局部变量：不是纯粹的网格表达式，带不到算子之后
        fill = kernel("fill", ["buf_ptr", "n", "BLOCK: tl.constexpr"],
                      "    const: BLOCK = 4\n    size: buf_ptr = 4\n    ensures: read(buf_ptr, offs) == old + 1\n",
                      "    offs = tl.arange(0, BLOCK)\n    old = tl.load(buf_ptr + offs)\n"
                      "    tl.store(buf_ptr + offs, old + 1)\n")
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar; copy")
        self.rejected(mod, fill, COPY.format(goal="1"), expect="无法带到")


class TestConcurrentWithCollective(unittest.TestCase):
    """算子可以与内核在同一个阶段（不同的流上并发）：内核不能访问算子写入的缓冲区。"""

    TOUCH = kernel("touch", ["buf_ptr", "n", "BLOCK: tl.constexpr"],
                   "    const: BLOCK = 4\n    size: buf_ptr = 4\n",
                   "    offs = tl.arange(0, BLOCK)\n    tl.store(buf_ptr + offs, 5)\n")

    def test_kernel_touching_the_collective_buffer_is_rejected(self):
        # 这就是真机上出问题的形状：一边在写 buf_ptr，另一边在 all_reduce(buf_ptr)
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar touch; copy")
        with self.assertRaises(TritonError) as caught:
            translate_triton(mod + FILL + self.TOUCH + COPY.format(goal="n_ranks"))
        self.assertIn("并发", str(caught.exception))
        self.assertIn("buf_ptr", str(caught.exception))

    def test_kernel_on_another_buffer_passes(self):
        touch = kernel("touch", ["other_ptr", "n", "BLOCK: tl.constexpr"],
                       "    const: BLOCK = 4\n    size: other_ptr = 4\n",
                       "    offs = tl.arange(0, BLOCK)\n    tl.store(other_ptr + offs, 5)\n")
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar touch; copy")
        report, program = run(mod, FILL, touch, COPY.format(goal="n_ranks"))
        self.assertEqual(report.status, "PASS", failed(report))
        self.assertTrue(any("并发" in note for note in program.notes))

    def test_reader_of_an_input_only_buffer_passes(self):
        # all_gather 只读 in_ptr：与它并发的内核只读 in_ptr 不算竞争
        fill = kernel("fill", ["in_ptr", "n", "BLOCK: tl.constexpr"],
                      "    const: BLOCK = 4\n    size: in_ptr = 4\n    ensures: read(in_ptr, offs) == offs\n",
                      "    offs = tl.arange(0, BLOCK)\n    tl.store(in_ptr + offs, offs)\n")
        peek = kernel("peek", ["in_ptr", "peek_ptr", "n", "BLOCK: tl.constexpr"],
                      "    const: BLOCK = 4\n    size: in_ptr = 4\n    size: peek_ptr = 4\n"
                      "    disjoint: in_ptr peek_ptr\n",
                      "    offs = tl.arange(0, BLOCK)\n    v = tl.load(in_ptr + offs)\n"
                      "    tl.store(peek_ptr + offs, v)\n")
        gather = kernel("gather", ["in_ptr", "out_ptr", "n", "BLOCK: tl.constexpr"],
                        "    const: BLOCK = 4\n    size: in_ptr = 4\n    size: out_ptr = 16\n"
                        "    disjoint: in_ptr out_ptr\n    ensures: read(out_ptr, 0) == 0\n",
                        "    offs = tl.arange(0, BLOCK)\n    v = tl.load(out_ptr + offs)\n"
                        "    tl.store(in_ptr + offs, v)\n")
        mod = module("ranks: 4", "collective: ag all_gather(in_ptr, out_ptr)", "launch: fill; ag peek; gather")
        report, _ = run(mod, fill, peek, gather)
        self.assertEqual(report.status, "PASS", failed(report))
        # 写 out_ptr（算子正在写的）就不行
        peek = peek.replace("tl.load(in_ptr + offs)", "tl.load(out_ptr + offs)").replace(
            "def peek(in_ptr, peek_ptr, n, BLOCK: tl.constexpr)", "def peek(in_ptr, out_ptr, peek_ptr, n, BLOCK: tl.constexpr)")
        peek = peek.replace("    disjoint: in_ptr peek_ptr\n", "    disjoint: in_ptr out_ptr\n    disjoint: in_ptr peek_ptr\n"
                            "    disjoint: out_ptr peek_ptr\n").replace("    size: peek_ptr = 4\n", "    size: peek_ptr = 4\n    size: out_ptr = 16\n")
        with self.assertRaises(TritonError) as caught:
            translate_triton(mod + fill + peek + gather)
        self.assertIn("out_ptr", str(caught.exception))

    def test_consumer_after_a_concurrent_phase_still_gets_the_contract(self):
        touch = kernel("touch", ["other_ptr", "n", "BLOCK: tl.constexpr"],
                       "    const: BLOCK = 4\n    size: other_ptr = 4\n",
                       "    offs = tl.arange(0, BLOCK)\n    tl.store(other_ptr + offs, 5)\n")
        mod = module("ranks: 4", "collective: ar all_reduce(buf_ptr, add)", "launch: fill; ar touch; copy")
        report, _ = run(mod, FILL, touch, COPY.format(goal="n_ranks + 1"))
        self.assertEqual(report.status, "FAIL")      # 契约照样到达 copy，copy 的后条件写错就不通过
