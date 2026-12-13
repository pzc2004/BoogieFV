"""TensorLean 报过的 bug 模式的最小复现（arXiv:2612.05654）。

TensorLean 在 FlashAttention-2/3/4、DeepGEMM、Liger Kernel 的生产内核里报了 66 个此前未知的 bug。
examples/tensorlean/ 给其中五类各写了一个带 bug 的最小 Triton 内核和一个修好的版本：
带 bug 的必须被拒收，修好的必须通过。第六类（不终止 / 死锁）里，循环不收敛在写了 decreases
之后能查出来（bugs/cases/infinite_loop/）；没写 decreases 时只验证部分正确性，
examples/python/grow_forever.py 记录的就是这种情况。
"""
import pathlib
import unittest

from boogiefv.pyfront import verify_python
from boogiefv.triton import verify_triton

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"


def triton(name):
    report, _ = verify_triton((EXAMPLES / "tensorlean" / name).read_text(encoding="utf-8"))
    return report


def failed(report):
    return [r for r in report.results if r.status == "invalid"]


class TestTensorLeanBugPatterns(unittest.TestCase):
    def test_tile_overlap_between_groups(self):
        """DeepGEMM：M 不是块大小的整数倍时，上一组的尾块写进下一组（数据竞争）。"""
        report = triton("grouped_tiles.py")
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(len(failed(report)), 1)
        self.assertIn("disjoint", failed(report)[0].vc.description)
        self.assertEqual(triton("grouped_tiles_fixed.py").status, "PASS")

    def test_cache_slot_spill(self):
        """FlashAttention-3：96 列的 tile 写进 80 列的缓存槽，后 16 列落到下一个 head（数据竞争）。"""
        report = triton("kv_cache_spill.py")
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(len(failed(report)), 1)
        self.assertIn("disjoint", failed(report)[0].vc.description)
        self.assertEqual(triton("kv_cache_spill_fixed.py").status, "PASS")

    def test_wrong_layout_out_of_bounds(self):
        """内存访问错误：读的时候多乘了一个 N。

        Z3 给出的反例不唯一：有时是读越界（定位到 tl.load 那一行），有时读还在界内但读错了元素
        （后条件不成立，定位到 tl.store 那一行）。两种都是这个 bug 的表现。
        """
        report = triton("layout_oob.py")
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(len(failed(report)), 1)
        self.assertIn("layout_oob_kernel_lane", failed(report)[0].vc.description)
        self.assertIn(failed(report)[0].vc.kind, ("assert", "entry"))
        self.assertIn(failed(report)[0].vc.line, (24, 25))
        self.assertEqual(triton("layout_oob_fixed.py").status, "PASS")

    def test_output_left_unwritten(self):
        """未初始化 / 输出没写到：掩码少写了一列。"""
        report = triton("unwritten_tail.py")
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(len(failed(report)), 1)
        self.assertIn("cover", failed(report)[0].vc.description)
        self.assertEqual(triton("unwritten_tail_fixed.py").status, "PASS")

    def test_nan_from_infinity_minus_infinity(self):
        """Liger Kernel：前条件只排除 NaN，两个操作数都是 -inf 时相减得 NaN。"""
        report = triton("softmax_rescale.py")
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(len(failed(report)), 1)
        self.assertEqual(failed(report)[0].vc.kind, "overflow")
        self.assertIn("不是有限值", failed(report)[0].vc.description)
        self.assertEqual(triton("softmax_rescale_fixed.py").status, "PASS")

    def test_non_termination_is_not_covered(self):
        """不终止 / 死锁：没写 decreases 时只验证部分正确性，这个函数会被判 PASS。"""
        report, _ = verify_python((EXAMPLES / "python" / "grow_forever.py").read_text(encoding="utf-8"))
        self.assertEqual(report.status, "PASS")


if __name__ == "__main__":
    unittest.main()
