"""自旋等待与标志：死锁检查（每个等待标志的 lane 都有一个排名更小的 lane 先置位）。"""
import unittest

from boogiefv.triton import TritonError, translate_triton, verify_triton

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
        self.assertIn("assume mem[(flag_ptr + pid + (-1))] != 0;", lane)
        self.assertNotIn("while", lane)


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
