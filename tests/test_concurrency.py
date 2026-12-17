"""并发层：先后顺序图的结构、查询与竞态义务。"""
import pathlib
import unittest

from boogiefv.triton import TritonError, translate_triton
from boogiefv.triton.concurrency import DEVICE, LANE, PROGRAM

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
        # 一条路径上 4 次访存：相邻两次之间一条程序顺序边，共 3 条（只在同一个 lane 上成立）；
        # barrier 两边各 2 个节点：2 条进、2 条出（只在同一个程序里的 lane 之间成立）
        self.assertEqual(sorted((e.kind, e.scope) for e in g.edges),
                         [("po", LANE)] * 3 + [("sync", PROGRAM)] * 4)

    def test_program_order_needs_the_same_lane(self):
        g = self.two_phase
        load_x, store_s, load_s, store_out = g.events
        self.assertTrue(g.happens_before(load_x, store_s, LANE))
        self.assertTrue(g.happens_before(load_x, store_out, LANE))
        self.assertFalse(g.happens_before(store_out, load_x, LANE))
        self.assertFalse(g.happens_before(load_x, store_s, PROGRAM))

    def test_barrier_orders_lanes_of_the_same_program_only(self):
        """tl.debug_barrier() 是 block 级同步：同一个程序里的 lane 隔着 barrier 有先后，
        不同程序的 lane 之间没有。"""
        g = self.two_phase
        before, after = g.phases()
        for a in before:
            for b in after:
                self.assertTrue(g.happens_before(a, b, PROGRAM))
                self.assertFalse(g.happens_before(b, a, PROGRAM))
                self.assertFalse(g.unordered(a, b, PROGRAM))
                self.assertFalse(g.happens_before(a, b, DEVICE))
                self.assertTrue(g.unordered(a, b, DEVICE))

    def test_same_phase_is_unordered_across_lanes(self):
        g = self.two_phase
        load_x, store_s, load_s, store_out = g.events
        for scope in (PROGRAM, DEVICE):
            self.assertTrue(g.unordered(load_x, store_s, scope))
            self.assertTrue(g.unordered(load_s, store_out, scope))
            self.assertTrue(g.unordered(store_s, store_s, scope))

    def test_race_obligations_of_two_phase(self):
        """同一阶段里的冲突对在两种 lane 关系下都无序；隔着 barrier 的冲突对（读 x–写 out、
        写 s–读 s、写 s–写 out）只在不同程序之间无序。读与读不算冲突。"""
        g = self.two_phase
        load_x, store_s, load_s, store_out = g.events
        self.assertEqual(g.race_obligations(),
                         [(load_x, store_s, PROGRAM), (load_x, store_s, DEVICE),
                          (load_x, store_out, DEVICE),
                          (store_s, store_s, PROGRAM), (store_s, store_s, DEVICE),
                          (store_s, load_s, DEVICE), (store_s, store_out, DEVICE),
                          (load_s, store_out, PROGRAM), (load_s, store_out, DEVICE),
                          (store_out, store_out, PROGRAM), (store_out, store_out, DEVICE)])

    def test_conflict_scope(self):
        """旁条件按 lane 关系生成：同一阶段的对要 (pid, lane) 都不同；隔着 barrier 的对只要 pid 不同。"""
        g = self.two_phase
        load_x, store_s, load_s, store_out = g.events
        self.assertEqual(g.conflict_scope(load_x, store_s), "lanes")
        self.assertEqual(g.conflict_scope(store_s, load_s), "programs")
        self.assertEqual(g.conflict_scope(store_out, store_out), "lanes")
        self.assertIsNone(g.conflict_scope(load_x, load_s))   # 读–读不冲突

    def test_kernel_without_barrier_has_one_phase(self):
        g = self.vector_add
        self.assertEqual(g.barriers, [])
        self.assertEqual([len(phase) for phase in g.phases()], [3])
        # 读 x–写 out、读 y–写 out、写 out–写 out，各在两种 lane 关系下无序
        self.assertEqual(len(g.race_obligations()), 6)

    def test_unordered_pairs_on_every_example(self):
        """现在的图只有程序顺序和 block 级 barrier 的段序：同一条路径上，同一个程序里的两个
        lane 之间无序 ⇔ 同一阶段；不同程序之间没有同步边，一律无序。barrier 只在部分路径上时
        （与 lane 无关的分支里），两条路径上的访存之间没有边。"""
        for path in sorted(EXAMPLES.glob("*.py")):
            with self.subTest(path.name):
                try:
                    program = translate_triton(path.read_text(encoding="utf-8"))
                except TritonError:
                    continue
                for g in program.graphs.values():
                    for a in g.events:
                        for b in g.events:
                            if a.path == b.path:
                                self.assertEqual(g.unordered(a, b, PROGRAM), a.phase == b.phase)
                            else:
                                self.assertTrue(g.unordered(a, b, PROGRAM))
                            self.assertTrue(g.unordered(a, b, DEVICE))

    def test_atomic_conflicts(self):
        """同种原子操作之间不算冲突（可交换）；不同种的原子操作之间、普通读写与原子操作之间算冲突。"""
        text = ("import triton\nimport triton.language as tl\n\n\n@triton.jit\n"
                "def k(x_ptr, out_ptr, BLOCK: tl.constexpr):\n"
                '    """triton-fv\n    const: BLOCK = 4\n    size: x_ptr = 4\n    size: out_ptr = 4\n'
                "    disjoint: x_ptr out_ptr\n\"\"\"\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    x = tl.load(x_ptr + offs)\n"
                "    tl.atomic_add(out_ptr, x)\n"
                "    tl.atomic_max(out_ptr, x)\n")
        g = translate_triton(text).graphs["k"]
        load, add, top = g.events
        self.assertEqual((str(add), str(top)), ("第 15 行原子加 out_ptr", "第 16 行原子 max out_ptr"))
        self.assertFalse(g.conflicts(add, add))
        self.assertTrue(g.conflicts(add, top))
        self.assertTrue(g.conflicts(load, add))
        self.assertTrue(g.conflicts(load, top))
        self.assertFalse(g.conflicts(load, load))

    def test_xchg_and_cas_conflicts(self):
        """交换、比较交换不可交换：与任何原子操作（包括同种的）都算冲突。"""
        text = ("import triton\nimport triton.language as tl\n\n\n@triton.jit\n"
                "def k(x_ptr, out_ptr, BLOCK: tl.constexpr):\n"
                '    """triton-fv\n    const: BLOCK = 4\n    size: x_ptr = 4\n    size: out_ptr = 4\n'
                "    disjoint: x_ptr out_ptr\n\"\"\"\n"
                "    offs = tl.arange(0, BLOCK)\n"
                "    x = tl.load(x_ptr + offs)\n"
                "    tl.atomic_xchg(out_ptr, x)\n"
                "    tl.atomic_xchg(out_ptr, x)\n"
                "    tl.atomic_cas(out_ptr, 0, x)\n"
                "    tl.atomic_add(out_ptr, x)\n")
        g = translate_triton(text).graphs["k"]
        _load, first, second, cas, add = g.events
        self.assertEqual((str(first), str(cas)), ("第 15 行原子交换 out_ptr", "第 17 行原子比较交换 out_ptr"))
        self.assertTrue(g.conflicts(first, second))
        self.assertTrue(g.conflicts(first, cas))
        self.assertTrue(g.conflicts(cas, cas))
        self.assertTrue(g.conflicts(cas, add))
        self.assertFalse(g.conflicts(add, add))

    def test_side_conditions_document_the_unordered_pair(self):
        procedures = dict(translate_triton(source("two_phase.py")).procedures)
        self.assertIn("图上无序", procedures["two_phase_kernel_indep_2_2"])
        # 隔着 barrier 的一对只在不同程序之间无序
        self.assertIn("仅在不同程序之间", procedures["two_phase_kernel_indep_2_1"])
