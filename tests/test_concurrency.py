"""并发层：先后顺序图的结构、查询与竞态义务。"""
import pathlib
import unittest

from boogiefv.triton import TritonError, translate_triton

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples" / "triton"


def source(name):
    return (EXAMPLES / name).read_text(encoding="utf-8")


class TestGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.two_phase = translate_triton(source("two_phase.py")).graphs["two_phase_kernel"]
        cls.vector_add = translate_triton(source("vector_add.py")).graphs["add_kernel"]

    def test_nodes_and_edges_of_two_phase(self):
        g = self.two_phase
        self.assertEqual([(e.kind, e.access.ptr, e.phase) for e in g.events],
                         [("load", "x_ptr", 0), ("store", "s_ptr", 0),
                          ("load", "s_ptr", 1), ("store", "out_ptr", 1)])
        self.assertEqual([len(phase) for phase in g.phases()], [2, 2])
        barrier_line = next(i for i, line in enumerate(source("two_phase.py").splitlines(), 1)
                            if "tl.debug_barrier()" in line)
        self.assertEqual([(b.index, b.line) for b in g.barriers], [(0, barrier_line)])
        self.assertIn("read(s_ptr, offsets)", g.barriers[0].invariant)
        # 一条路径上 4 次访存：相邻两次之间一条程序顺序边，共 3 条；
        # barrier 两边各 2 个节点：2 条进、2 条出
        self.assertEqual(sorted(e.kind for e in g.edges),
                         ["po", "po", "po", "sync", "sync", "sync", "sync"])

    def test_program_order_needs_the_same_lane(self):
        g = self.two_phase
        load_x, store_s, load_s, store_out = g.events
        self.assertTrue(g.happens_before(load_x, store_s, same_lane=True))
        self.assertTrue(g.happens_before(load_x, store_out, same_lane=True))
        self.assertFalse(g.happens_before(store_out, load_x, same_lane=True))
        self.assertFalse(g.happens_before(load_x, store_s))

    def test_barrier_orders_every_pair_of_lanes(self):
        g = self.two_phase
        before, after = g.phases()
        for a in before:
            for b in after:
                self.assertTrue(g.happens_before(a, b))
                self.assertFalse(g.happens_before(b, a))
                self.assertFalse(g.unordered(a, b))

    def test_same_phase_is_unordered_across_lanes(self):
        g = self.two_phase
        load_x, store_s, load_s, store_out = g.events
        self.assertTrue(g.unordered(load_x, store_s))
        self.assertTrue(g.unordered(load_s, store_out))
        self.assertTrue(g.unordered(store_s, store_s))

    def test_race_obligations_of_two_phase(self):
        """读 x–写 s、写 s–写 s、读 s–写 out、写 out–写 out；读与读不算冲突，
        写 s 与读 s 隔着 barrier 有先后。"""
        g = self.two_phase
        load_x, store_s, load_s, store_out = g.events
        self.assertEqual(g.race_obligations(),
                         [(load_x, store_s), (store_s, store_s),
                          (load_s, store_out), (store_out, store_out)])

    def test_kernel_without_barrier_has_one_phase(self):
        g = self.vector_add
        self.assertEqual(g.barriers, [])
        self.assertEqual([len(phase) for phase in g.phases()], [3])
        self.assertEqual(len(g.race_obligations()), 3)   # 读 x–写 out、读 y–写 out、写 out–写 out

    def test_unordered_is_phase_equality_on_every_example(self):
        """现在的图只有程序顺序和顶层 barrier 的段序：不同 lane 之间无序 ⇔ 同一阶段。"""
        for path in sorted(EXAMPLES.glob("*.py")):
            with self.subTest(path.name):
                try:
                    program = translate_triton(path.read_text(encoding="utf-8"))
                except TritonError:
                    continue
                for g in program.graphs.values():
                    for a in g.events:
                        for b in g.events:
                            self.assertEqual(g.unordered(a, b), a.phase == b.phase)

    def test_side_conditions_document_the_unordered_pair(self):
        text = dict(translate_triton(source("two_phase.py")).procedures)["two_phase_kernel_indep_2_2"]
        self.assertIn("图上无序", text)
