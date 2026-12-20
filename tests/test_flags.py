"""自旋等待与标志：死锁检查（每个等待标志的 lane 都有一个排名更小的 lane 先置位）与 release: 数据传递。"""
import pathlib
import unittest

from boogiefv.triton import TritonError, translate_triton, verify_triton

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples" / "triton"


def source(name):
    return (EXAMPLES / name).read_text(encoding="utf-8")


HEAD = ("import triton\nimport triton.language as tl\n\n\n"
        "@triton.jit\n"
        "def flag_kernel(flag_ptr, x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):\n"
        '    """triton-fv\n'
        "    const: BLOCK = 4\n"
        "    size: flag_ptr = 64\n"
        "    size: x_ptr = n_elements\n"
        "    size: out_ptr = n_elements\n"
        "    disjoint: flag_ptr x_ptr out_ptr\n"
        "    disjoint: flag_ptr out_ptr\n"
        "    assumes: n_elements >= 0\n"
        "    assumes: n_elements <= n_programs0 * 4\n"
        "    assumes: n_programs0 <= 16\n"
        '    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) * 2\n'
        '    """\n'
        "    pid = tl.program_id(axis=0)\n")
BODY = ("    offsets = pid * BLOCK + tl.arange(0, BLOCK)\n"
        "    mask = offsets < n_elements\n"
        "    x = tl.load(x_ptr + offsets, mask=mask)\n"
        "    tl.store(out_ptr + offsets, x * 2, mask=mask)\n")
RELEASE = "    tl.store(flag_ptr + pid, 1)\n"
CHAIN_WAIT = "    if pid > 0:\n        while tl.load(flag_ptr + pid - 1) == 0:\n            pass\n"


def kernel(wait=CHAIN_WAIT, release=RELEASE, head=HEAD):
    return head + wait + BODY + release


def failed(report):
    return [r.vc.description for r in report.results if r.status != "valid"]


class TestDeadlock(unittest.TestCase):
    def test_program_chain_passes(self):
        """程序 p 等程序 p-1 的标志：排名更小，验证通过；标志指针不参与地址互不相同的旁条件。"""
        report, program = verify_triton(kernel())
        self.assertEqual(report.status, "PASS")
        names = [name for name, _ in program.procedures]
        self.assertIn("flag_kernel_wait_1", names)
        self.assertFalse([n for n in names if "disjoint_2" in n or "indep_1_2" in n or "cover_2" in n])

    def test_cycle_is_deadlock(self):
        """等下一个程序的标志：等待关系成环，死锁检查失败。"""
        wait = ("    if pid < n_programs0 - 1:\n"
                "        while tl.load(flag_ptr + pid + 1) == 0:\n            pass\n")
        report, _ = verify_triton(kernel(wait))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in text for text in failed(report)))

    def test_waiting_for_own_flag_is_deadlock(self):
        report, _ = verify_triton(kernel("    while tl.load(flag_ptr + pid) == 0:\n        pass\n"))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in text for text in failed(report)))

    def test_flag_nobody_sets_is_deadlock(self):
        report, _ = verify_triton(kernel(release=""))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in text for text in failed(report)))

    def test_release_value_must_end_the_wait(self):
        """置的值还是等待条件里的值（0）：等不到。"""
        report, _ = verify_triton(kernel(release="    tl.store(flag_ptr + pid, 0)\n"))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in text for text in failed(report)))

    def test_lane_chain_passes(self):
        """每个 lane 等前一个 lane 的标志（最后一个 lane 等上一个程序的最后一个 lane）。"""
        wait = ("    lane = tl.arange(0, BLOCK)\n"
                "    if pid * BLOCK + lane > 0:\n"
                "        while tl.load(flag_ptr + pid * BLOCK + lane - 1) == 0:\n            pass\n")
        release = "    tl.store(flag_ptr + pid * BLOCK + lane, 1)\n"
        report, _ = verify_triton(kernel(wait, release))
        self.assertEqual(report.status, "PASS")

    def test_lane_cycle_is_deadlock(self):
        wait = ("    lane = tl.arange(0, BLOCK)\n"
                "    if pid * BLOCK + lane < n_programs0 * BLOCK - 1:\n"
                "        while tl.load(flag_ptr + pid * BLOCK + lane + 1) == 0:\n            pass\n")
        release = "    tl.store(flag_ptr + pid * BLOCK + lane, 1)\n"
        report, _ = verify_triton(kernel(wait, release))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in text for text in failed(report)))

    def test_flag_already_set_at_entry(self):
        """标志数组的第 0 个位置在入口时就不是 0：程序 0 不用等任何人。"""
        head = HEAD.replace("    assumes: n_programs0 <= 16\n",
                            "    assumes: n_programs0 <= 16\n    requires: read(flag_ptr, 0) != 0\n")
        source = kernel("    while tl.load(flag_ptr + pid) == 0:\n        pass\n",
                        "    tl.store(flag_ptr + pid + 1, 1)\n", head)
        report, _ = verify_triton(source)
        self.assertEqual(report.status, "PASS")

    def test_not_equal_form(self):
        wait = "    if pid > 0:\n        while tl.load(flag_ptr + pid - 1) != 1:\n            pass\n"
        report, _ = verify_triton(kernel(wait))
        self.assertEqual(report.status, "PASS")

    def test_wait_emits_assume_not_a_loop(self):
        """逐 lane 过程里等待之后标志满足退出条件，不展开成循环（具体重放不会卡住）。"""
        program = translate_triton(kernel())
        lane = next(text for name, text in program.procedures if name.endswith("_lane"))
        self.assertIn("mem[(flag_ptr + pid + (-1))] := __t", lane)
        self.assertIn("!= 0;", lane)
        self.assertNotIn("while", lane)


def cover_source():
    """覆盖性检查走存在量词形式（out_ptr 写了两次、偏移带平移），入口时标志还没置位。"""
    return ("import triton\nimport triton.language as tl\n\n\n"
            "@triton.jit\n"
            "def cover_kernel(flag_ptr, x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):\n"
            '    """triton-fv\n'
            "    const: BLOCK = 4\n"
            "    size: flag_ptr = 64\n"
            "    size: x_ptr = n_elements\n"
            "    size: out_ptr = 2 * n_elements\n"
            "    disjoint: flag_ptr x_ptr out_ptr\n"
            "    disjoint: flag_ptr out_ptr\n"
            "    assumes: n_elements >= 0\n"
            "    assumes: n_elements <= n_programs0 * 4\n"
            "    assumes: n_programs0 <= 16\n"
            "    requires: read(flag_ptr, 0) == 0\n"
            '    """\n'
            "    pid = tl.program_id(axis=0)\n"
            "    offsets = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "    mask = offsets < n_elements\n"
            "    if pid > 0:\n"
            "        while tl.load(flag_ptr + pid - 1) == 0:\n            pass\n"
            "    x = tl.load(x_ptr + offsets, mask=mask)\n"
            "    tl.store(out_ptr + offsets, x * 2, mask=mask)\n"
            "    tl.store(out_ptr + offsets + n_elements, x * 3, mask=mask)\n"
            "    tl.store(flag_ptr + pid, 1)\n")


class TestCoverage(unittest.TestCase):
    def test_precondition_on_memory_is_a_hypothesis_not_a_witness_condition(self):
        """requires: 说的是入口时的内存满足什么（整个内核的前提），不是见证 lane 自己的条件。"""
        report, _ = verify_triton(cover_source())
        self.assertEqual(report.status, "PASS", failed(report))

    def test_without_the_precondition_the_flag_may_be_set_at_entry(self):
        # 没有 requires: 时入口检查不成立，wait 可能在入口时就退出：死锁检查只要求"有人置位"
        source = cover_source().replace("    requires: read(flag_ptr, 0) == 0\n", "")
        report, _ = verify_triton(source)
        self.assertEqual(report.status, "PASS", failed(report))


class TestFlagForms(unittest.TestCase):
    def assertRejected(self, source, fragment):
        with self.assertRaises(TritonError) as caught:
            translate_triton(source)
        self.assertIn(fragment, str(caught.exception))

    def test_while_with_body(self):
        self.assertRejected(kernel("    if pid > 0:\n        while tl.load(flag_ptr + pid - 1) == 0:\n"
                                   "            x = 1\n"),
                            "只支持自旋等待")

    def test_ordinary_load_of_flag(self):
        self.assertRejected(kernel(CHAIN_WAIT + "    y = tl.load(flag_ptr + pid)\n"), "标志指针")

    def test_masked_release(self):
        self.assertRejected(kernel(release="    tl.store(flag_ptr + pid, 1, mask=pid > 0)\n"), "不能带掩码")

    def test_non_constant_release(self):
        self.assertRejected(kernel(release="    tl.store(flag_ptr + pid, n_elements)\n"), "整数常量")

    def test_wait_in_for_loop(self):
        head = HEAD.replace("    assumes: n_programs0 <= 16\n",
                            "    assumes: n_programs0 <= 16\n    invariant: 0 <= k and k <= 2\n")
        source = kernel("    for k in range(0, 2):\n"
                        "        if pid > 0:\n"
                        "            while tl.load(flag_ptr + pid - 1) == 0:\n                pass\n",
                        head=head)
        self.assertRejected(source, "for 循环")

    def test_non_affine_flag_address(self):
        self.assertRejected(kernel("    if pid > 0:\n"
                                   "        while tl.load(flag_ptr + (pid + 1) % 3) == 0:\n            pass\n"),
                            "整数线性组合")

    def test_wait_depending_on_loaded_value(self):
        self.assertRejected(kernel("    y = tl.load(x_ptr)\n"
                                   "    if y > 0:\n"
                                   "        while tl.load(flag_ptr + pid) == 0:\n            pass\n"),
                            "读进来的值")

    def test_two_dimensional_grid(self):
        head = HEAD.replace("def flag_kernel(flag_ptr, x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):",
                            "def flag_kernel(flag_ptr, x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):")
        source = (head + "    pid_m = tl.program_id(axis=0)\n    pid_n = tl.program_id(axis=1)\n"
                  "    if pid_m > 0:\n        while tl.load(flag_ptr + pid_m - 1) == 0:\n            pass\n"
                  + BODY + "    tl.store(flag_ptr + pid_m, 1)\n")
        self.assertRejected(source, "一维 grid")


PUBLISH_DOC = ("    requires: pid <= 0 or read(flag_ptr, pid - 1) == 0\n"
               "    release: not mask or read(data_ptr, offsets) == read(x_ptr, offsets) * 2\n"
               "    ensures: pid != 0 or not mask or read(out_ptr, offsets) == read(x_ptr, offsets) * 4\n"
               "    ensures: pid <= 0 or not mask or read(out_ptr, offsets) == read(x_ptr, offsets - BLOCK) * 4\n")
PUBLISH_REQUIRES = "    requires: pid <= 0 or read(flag_ptr, pid - 1) == 0\n"


def publish(doc=PUBLISH_DOC, requires=PUBLISH_REQUIRES):
    """发布-等待：每个程序把自己的结果写进 data_ptr 并置位，后一个程序等它的标志再读那一段。"""
    return ("import triton\nimport triton.language as tl\n\n\n"
            "@triton.jit\n"
            "def publish_kernel(flag_ptr, x_ptr, data_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):\n"
            '    """triton-fv\n'
            "    const: BLOCK = 4\n"
            "    size: flag_ptr = 64\n"
            "    size: x_ptr = n_elements\n"
            "    size: data_ptr = n_elements\n"
            "    size: out_ptr = n_elements\n"
            "    disjoint: flag_ptr x_ptr out_ptr\n"
            "    disjoint: flag_ptr data_ptr\n"
            "    disjoint: flag_ptr x_ptr\n"
            "    disjoint: x_ptr data_ptr\n"
            "    disjoint: data_ptr out_ptr\n"
            "    disjoint: x_ptr out_ptr\n"
            "    assumes: n_elements >= 0\n"
            "    assumes: n_elements <= n_programs0 * 4\n"
            "    assumes: n_programs0 <= 16\n"
            + requires + doc + '    """\n'
            "    pid = tl.program_id(axis=0)\n"
            "    offsets = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "    mask = offsets < n_elements\n"
            "    x = tl.load(x_ptr + offsets, mask=mask)\n"
            "    tl.store(data_ptr + offsets, x * 2, mask=mask)\n"
            '    tl.atomic_xchg(flag_ptr + pid, 1, sem="release")\n'
            "    if pid > 0:\n"
            '        while tl.atomic_add(flag_ptr + pid - 1, 0, sem="acquire") == 0:\n'
            "            pass\n"
            "        d = tl.load(data_ptr + offsets - BLOCK, mask=mask)\n"
            "        tl.store(out_ptr + offsets, d * 2, mask=mask)\n"
            "    else:\n"
            "        tl.store(out_ptr + offsets, x * 4, mask=mask)\n")


class TestRelease(unittest.TestCase):
    def test_data_published_before_the_flag_is_visible_after_the_wait(self):
        report, program = verify_triton(publish())
        self.assertEqual(report.status, "PASS", failed(report))
        names = [name for name, _ in program.procedures]
        self.assertIn("publish_kernel_release0", names)
        self.assertIn("publish_kernel_flaginit_1", names)

    def test_wrong_release_invariant(self):
        doc = PUBLISH_DOC.replace("read(x_ptr, offsets) * 2", "read(x_ptr, offsets) * 3")
        report, _ = verify_triton(publish(doc))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("publish_kernel_lane" in text for text in failed(report)))

    def test_without_release_line_the_data_is_not_known(self):
        """没有 release: 行时等待之后读到的数据是任意的，后条件证不出来（不能靠空真的路径蒙混过去）。"""
        doc = "".join(line + "\n" for line in PUBLISH_DOC.splitlines() if "release:" not in line)
        report, _ = verify_triton(publish(doc))
        self.assertEqual(report.status, "FAIL")

    def test_without_release_line_the_published_read_is_unordered(self):
        """没有 release: 行时等待可能在入口时就退出：等待之后读置位方写的数据按无序处理，要证地址不同。"""
        doc = "".join(line + "\n" for line in PUBLISH_DOC.splitlines() if "release:" not in line)
        report, _ = verify_triton(publish(doc))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("数据竞争检查" in text for text in failed(report)), failed(report))

    def test_flag_must_be_unset_at_entry(self):
        """入口时标志可能已经置位：等待可能立即退出，数据不来自内核里的置位。"""
        doc = "".join(line + "\n" for line in PUBLISH_DOC.splitlines() if "requires:" not in line)
        report, _ = verify_triton(publish(doc, requires=""))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("入口检查" in text for text in failed(report)))

    def test_release_line_count_must_match(self):
        with self.assertRaises(TritonError) as caught:
            translate_triton(publish(PUBLISH_DOC + "    release: read(data_ptr, offsets) == 0\n"))
        self.assertIn("release:", str(caught.exception))

    def test_release_must_describe_what_the_lane_wrote(self):
        doc = PUBLISH_DOC.replace("read(data_ptr, offsets) == read(x_ptr, offsets) * 2",
                                  "read(out_ptr, offsets) == read(x_ptr, offsets) * 2")
        with self.assertRaises(TritonError) as caught:
            translate_triton(publish(doc))
        self.assertIn("release:", str(caught.exception))

    def test_example(self):
        report, _ = verify_triton(source("flag_publish.py"))
        self.assertEqual(report.status, "PASS", failed(report))

    def test_plain_load_and_store_cannot_carry_data(self):
        """普通的 tl.load / tl.store 没有顺序保证：用了 release: 就必须换成带语义的原子操作。"""
        plain = publish().replace('tl.atomic_xchg(flag_ptr + pid, 1, sem="release")',
                                  "tl.store(flag_ptr + pid, 1)")
        with self.assertRaises(TritonError) as caught:
            translate_triton(plain)
        self.assertIn("sem=", str(caught.exception))
        plain = publish().replace('tl.atomic_add(flag_ptr + pid - 1, 0, sem="acquire")',
                                  "tl.load(flag_ptr + pid - 1)")
        with self.assertRaises(TritonError) as caught:
            translate_triton(plain)
        self.assertIn("acquire", str(caught.exception))

    def test_relaxed_or_block_local_atomics_are_rejected(self):
        for sem, scope in (("relaxed", "gpu"), ("acquire", "cta"), ("release", "gpu")):
            text = publish().replace('tl.atomic_add(flag_ptr + pid - 1, 0, sem="acquire")',
                                     f'tl.atomic_add(flag_ptr + pid - 1, 0, sem="{sem}", scope="{scope}")')
            with self.assertRaises(TritonError):
                translate_triton(text)
        bad = publish().replace('sem="acquire"', 'sem="consume"')
        with self.assertRaises(TritonError) as caught:
            translate_triton(bad)
        self.assertIn("sem=", str(caught.exception))

    def test_compare_and_swap_wait(self):
        text = publish().replace('tl.atomic_add(flag_ptr + pid - 1, 0, sem="acquire")',
                                 'tl.atomic_cas(flag_ptr + pid - 1, 0, 0, sem="acquire")')
        report, _ = verify_triton(text)
        self.assertEqual(report.status, "PASS", failed(report))
        wrong = publish().replace('tl.atomic_add(flag_ptr + pid - 1, 0, sem="acquire")',
                                  'tl.atomic_cas(flag_ptr + pid - 1, 0, 1, sem="acquire")')
        with self.assertRaises(TritonError):
            translate_triton(wrong)


def two_kernels(alias=True, producer_value=1):
    """两个内核按 launch: 先后启动：producer 置标志，consumer 等它的标志（alias: 声明是同一块缓冲区）。"""
    return ('"""triton-fv\nlaunch: producer; consumer\n'
            + ("alias: consumer.flag_ptr producer.flag_ptr\n" if alias else "")
            + '"""\nimport triton\nimport triton.language as tl\n\n\n'
            "@triton.jit\n"
            "def producer(flag_ptr, x_ptr, data_ptr, n_elements, BLOCK: tl.constexpr):\n"
            '    """triton-fv\n'
            "    const: BLOCK = 4\n"
            "    size: flag_ptr = 64\n"
            "    size: x_ptr = n_elements\n"
            "    size: data_ptr = n_elements\n"
            "    disjoint: flag_ptr x_ptr data_ptr\n"
            "    disjoint: flag_ptr data_ptr\n"
            "    disjoint: x_ptr data_ptr\n"
            "    assumes: n_elements >= 0\n"
            "    assumes: n_elements <= n_programs0 * 4\n"
            "    assumes: n_programs0 <= 16\n"
            '    """\n'
            "    pid = tl.program_id(axis=0)\n"
            "    offsets = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "    mask = offsets < n_elements\n"
            "    x = tl.load(x_ptr + offsets, mask=mask)\n"
            "    tl.store(data_ptr + offsets, x * 2, mask=mask)\n"
            f'    tl.atomic_xchg(flag_ptr + pid, {producer_value}, sem="release")\n'
            "\n\n"
            "@triton.jit\n"
            "def consumer(flag_ptr, data_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):\n"
            '    """triton-fv\n'
            "    const: BLOCK = 4\n"
            "    size: flag_ptr = 64\n"
            "    size: data_ptr = n_elements\n"
            "    size: out_ptr = n_elements\n"
            "    disjoint: flag_ptr data_ptr out_ptr\n"
            "    disjoint: flag_ptr out_ptr\n"
            "    disjoint: data_ptr out_ptr\n"
            "    assumes: n_elements >= 0\n"
            "    assumes: n_elements <= n_programs0 * 4\n"
            "    assumes: n_programs0 <= 16\n"
            '    """\n'
            "    pid = tl.program_id(axis=0)\n"
            "    offsets = pid * BLOCK + tl.arange(0, BLOCK)\n"
            "    mask = offsets < n_elements\n"
            "    if pid > 0:\n"
            '        while tl.atomic_add(flag_ptr + pid - 1, 0, sem="acquire") == 0:\n'
            "            pass\n"
            "    d = tl.load(data_ptr + offsets, mask=mask)\n"
            "    tl.store(out_ptr + offsets, d + 1, mask=mask)\n")


class TestAcrossKernels(unittest.TestCase):
    def test_wait_satisfied_by_an_earlier_kernel(self):
        report, program = verify_triton(two_kernels())
        self.assertEqual(report.status, "PASS", failed(report))
        self.assertIn("consumer_wait_1", [name for name, _ in program.procedures])

    def test_without_alias_the_buffers_are_unrelated(self):
        report, _ = verify_triton(two_kernels(alias=False))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in text for text in failed(report)))

    def test_earlier_kernel_sets_a_value_that_does_not_end_the_wait(self):
        report, _ = verify_triton(two_kernels(producer_value=0))
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in text for text in failed(report)))

    def test_producer_may_only_set_flags(self):
        """被 alias: 声明成标志的指针，在置位的那个内核里只能用来置位。"""
        text = two_kernels().replace("    tl.atomic_xchg(flag_ptr + pid, 1, sem=\"release\")\n",
                                     "    y = tl.load(flag_ptr + pid)\n"
                                     "    tl.atomic_xchg(flag_ptr + pid, 1, sem=\"release\")\n")
        with self.assertRaises(TritonError) as caught:
            translate_triton(text)
        self.assertIn("标志指针", str(caught.exception))

    def test_example(self):
        report, _ = verify_triton(source("flag_two_kernels.py"))
        self.assertEqual(report.status, "PASS", failed(report))
