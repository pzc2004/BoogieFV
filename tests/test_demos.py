"""文档演示里的内核：结论与演示里写的一致。

演示（docs/demos/）里的命令和输出是给人照着敲的；这些测试保证演示用的内核仍然得到演示里写的结论。
"""
import pathlib
import unittest

from boogiefv.triton import TritonError, verify_triton

KERNELS = pathlib.Path(__file__).resolve().parent.parent / "docs" / "demos" / "kernels"


def run(name):
    return verify_triton((KERNELS / name).read_text(encoding="utf-8"))


def failed(report):
    return [r.vc.description for r in report.results if r.status != "valid"]


class TestDemoKernels(unittest.TestCase):
    def test_lock_invariant_preserved(self):
        report, _ = run("lock_ok.py")
        self.assertEqual(report.status, "PASS", failed(report))

    def test_lock_invariant_broken(self):
        report, _ = run("lock_bad.py")
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("锁不变式不成立" in text and "释放锁之前" in text for text in failed(report)))

    def test_collective_contract(self):
        report, program = run("coll_demo_ok.py")
        self.assertEqual(report.status, "PASS", failed(report))
        self.assertTrue(any("集合通信 ar" in note for note in program.notes))

    def test_collective_wrong_postcondition(self):
        report, _ = run("coll_demo.py")
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("copy_lane" in text for text in failed(report)))

    def test_p2p_without_wait_is_a_cross_rank_race(self):
        report, _ = run("ring_no_wait.py")
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("数据竞争检查（跨 rank）" in text for text in failed(report)))

    def test_p2p_wrong_index_fails_the_deadlock_check(self):
        report, _ = run("ring_wrong_index.py")
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(any("死锁检查" in text for text in failed(report)))

    def test_p2p_cycle_is_rejected(self):
        with self.assertRaises(TritonError) as cm:
            run("ring_cycle.py")
        self.assertIn("跨 rank 等待成环", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
