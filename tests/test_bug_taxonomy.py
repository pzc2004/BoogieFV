"""bug 分类体系：结构完整，每个样例的静态结论与触发数据重放的结论都符合预期。

bugs/taxonomy.json 是自顶向下的缺陷分类（叶子节点挂样例），bugs/cases/<id>/ 里是带 bug 的
代码、修好的代码和会出错的数据。样例分两类：
  检出：验证器拒收带 bug 的代码；
  漏检：验证器判 PASS，但重放时 bug 确实发生（验证器查不出来的类型，或规约太弱）。
"""
import unittest

from boogiefv.bugtax import Taxonomy, check_case, summarize
from boogiefv.schedule import run_triton

# 已知的漏检：验证器判 PASS、重放却出错的三类
KNOWN_MISSES = {"atomic_return", "infinite_loop", "weak_spec"}


class TestTaxonomy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.taxonomy = Taxonomy()
        cls.results = {case_id: check_case(case)
                       for case_id, case in cls.taxonomy.cases.items()}

    def test_structure(self):
        self.assertEqual(self.taxonomy.problems(), [])

    def test_top_level_categories(self):
        roots = self.taxonomy.roots()
        self.assertEqual([n.id for n in roots], ["defect"])
        self.assertEqual({n.id for n in self.taxonomy.children("defect")},
                         {"memory", "race", "coverage", "functional", "numerical", "termination",
                          "spec", "unmodeled"})

    def test_every_case_matches_expectations(self):
        for case_id, verdicts in self.results.items():
            for artifact, verdict in verdicts.items():
                with self.subTest(case=case_id, artifact=artifact):
                    self.assertTrue(
                        verdict.ok,
                        f"静态 {verdict.static}（{verdict.detail}），"
                        f"重放 {verdict.replay}（{verdict.replay_detail}）")

    def test_fixed_versions_pass(self):
        """修好的版本都通过验证；重放时要么正常，要么这组触发数据本身违反它新增的前条件。"""
        for case_id, verdicts in self.results.items():
            with self.subTest(case=case_id):
                self.assertEqual(verdicts["fixed"].static, "pass")
                self.assertIn(verdicts["fixed"].replay, ("ok", "precondition"))

    def test_known_misses(self):
        """漏检的样例正好是登记在案的三类。"""
        misses = {case_id for case_id, verdicts in self.results.items()
                  if verdicts["buggy"].static == "pass"}
        self.assertEqual(misses, KNOWN_MISSES)
        for case_id in misses:
            with self.subTest(case=case_id):
                # 漏检的样例在触发数据上确实会出错
                self.assertNotEqual(self.results[case_id]["buggy"].replay, "ok")

    def test_weak_spec_is_caught_once_the_spec_is_complete(self):
        """规约太弱导致的漏检：同一份实现补全规约后就被拒收。"""
        verdicts = self.results["weak_spec"]
        self.assertEqual(verdicts["buggy"].static, "pass")
        self.assertEqual(verdicts["buggy"].replay, "wrong")
        self.assertEqual(verdicts["strict"].static, "reject")
        self.assertEqual(verdicts["strict"].replay, "postcondition")

    def test_races_are_reproduced_with_a_pinned_schedule(self):
        """写-写、读-写、跨内核、原子混用：重放时换一种调度，最终内存就不同。"""
        for case_id in ("ww_tile_overlap", "ww_slot_spill", "ww_scatter",
                        "race_inplace_stencil", "kernel_concurrent", "atomic_mixed"):
            with self.subTest(case=case_id):
                self.assertEqual(self.results[case_id]["buggy"].replay, "race")

    def test_summary(self):
        counts = summarize(self.results)
        self.assertEqual(sum(counts.values()), len(self.taxonomy.cases))
        self.assertEqual(counts["漏检"], len(KNOWN_MISSES))

    def test_documented_replay_values(self):
        """文档和 case.json 的 note 里引用的重放数值，与实际重放一致。"""
        case = self.taxonomy.cases["atomic_return"]
        forward = run_triton(case.source("buggy"), case.trigger_for("buggy"), "sequential")
        backward = run_triton(case.source("buggy"), case.trigger_for("buggy"), "reverse")
        out = lambda run: [run.state["mem"].get(200 + i) for i in range(3)]   # noqa: E731
        self.assertEqual(out(forward), [0, 1, 3])
        self.assertEqual(out(backward), [5, 3, 0])

    def test_render(self):
        lines = self.taxonomy.render(self.results)
        text = "\n".join(lines)
        for case in self.taxonomy.cases.values():
            self.assertIn(case.title, text)
        self.assertIn("检出", text)


if __name__ == "__main__":
    unittest.main()
