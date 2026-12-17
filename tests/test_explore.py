"""有界模型检测（DPOR）：穷举逐 lane 过程的交错，列出所有可能的最终内存。"""
import pathlib
import random
import unittest

from boogiefv.explore import explore_triton, state_key

ROOT = pathlib.Path(__file__).resolve().parent.parent
TRITON = ROOT / "examples" / "triton"
TENSORLEAN = ROOT / "examples" / "tensorlean"


def read(directory, name):
    return (directory / name).read_text(encoding="utf-8")


def values(exploration, base, n=1, name="mem"):
    """每个最终状态里 name 这张图在 [base, base + n) 上的值。"""
    return sorted({tuple(state[name].get(base + i) for i in range(n))
                   for state in exploration.states})


class TestExplore(unittest.TestCase):
    def setUp(self):
        self.scatter = {"args": {"n_elements": 4, "n_vocab": 3}, "grid": {"n_programs0": 1},
                        "buffers": {"x_ptr": {"base": 0, "size": 4, "init": [1, 2, 3, 4]},
                                    "idx_ptr": {"base": 100, "size": 4, "init": [0, 0, 1, 2]},
                                    "out_ptr": {"base": 200, "size": 3}}}
        self.stencil = {"args": {"n_elements": 4}, "grid": {"n_programs0": 1},
                        "buffers": {"x_ptr": {"base": 0, "size": 5, "init": [1, 2, 4, 8, 16]},
                                    "out_ptr": {"base": 100, "size": 4}}}
        self.two_phase = {"args": {"n_elements": 8}, "grid": {"n_programs0": 2},
                          "buffers": {"x_ptr": {"base": 0, "size": 8, "init": "iota"},
                                      "s_ptr": {"base": 100, "size": 8},
                                      "out_ptr": {"base": 200, "size": 8}}}

    def test_lost_update_is_found(self):
        """两个 lane 都命中下标 0：穷举得到 1、2、3 三种结果。"""
        ex = explore_triton(read(TRITON, "scatter_add.py"), self.scatter, lanes=[[0, 0], [0, 1]])
        self.assertTrue(ex.complete)
        self.assertEqual(values(ex, 200), [(1,), (2,), (3,)])

    def test_atomic_add_has_one_outcome(self):
        ex = explore_triton(read(TRITON, "atomic_scatter_add.py"), self.scatter,
                            lanes=[[0, 0], [0, 1]])
        self.assertEqual(values(ex, 200), [(3,)])
        self.assertEqual(len(ex.states), 1)

    def test_independent_lanes_are_explored_once(self):
        """写不同地址的 lane 互不相关：只有一种结果，也只探索一条执行。"""
        trigger = {"args": {"n_elements": 4}, "grid": {"n_programs0": 1},
                   "buffers": {"x_ptr": {"base": 0, "size": 4, "init": [1, 2, 3, 4]},
                               "y_ptr": {"base": 100, "size": 4, "init": [10, 20, 30, 40]},
                               "out_ptr": {"base": 200, "size": 4}}}
        ex = explore_triton(read(TRITON, "vector_add.py"), trigger, lanes=[[0, 0], [0, 1]])
        self.assertEqual(ex.executions, 1)
        self.assertEqual(len(ex.states), 1)
        self.assertEqual(values(ex, 200, 2), [(11, 22)])

    def test_barrier_makes_the_outcome_unique(self):
        """同一个程序里：有 barrier 时第二段读到的总是邻居写完的值，只有一种结果；
        没有 barrier：读到旧值，结果有两种。"""
        trigger, lanes = self.two_phase, [[0, 0], [0, 1]]
        ex = explore_triton(read(TRITON, "two_phase.py"), trigger, lanes=lanes)
        self.assertTrue(ex.complete)
        self.assertEqual(ex.executions, 1)
        # lane 0 读到 lane 1 写的 s[1] = 1；lane 1 读 s[2]，参与的 lane 里没有谁写它
        self.assertEqual(values(ex, 200, 2, "mem1"), [(1, 0)])
        ex = explore_triton(read(TRITON, "two_phase_bug.py"), trigger, lanes=lanes)
        self.assertEqual(values(ex, 200, 2, "mem"), [(0, 0), (1, 0)])

    def test_barrier_does_not_synchronize_programs(self):
        """barrier 只同步同一个程序里的 lane：两个程序互相读对方写的地址，谁先跑完谁先读，
        结果有两种。"""
        source = read(TRITON, "two_phase.py").replace(
            "y = tl.load(s_ptr + pid * BLOCK + (lane + 1) % BLOCK, mask=mask)",
            "y = tl.load(s_ptr + (1 - pid) * BLOCK + lane, mask=mask)")
        ex = explore_triton(source, self.two_phase, lanes=[[0, 0], [1, 0]])
        self.assertTrue(ex.complete)
        self.assertEqual(values(ex, 200, 2, "mem1"), [(0, 0), (4, 0)])

    def test_order_dependent_writes(self):
        trigger = {"args": {"M": 200}, "grid": {"n_programs0": 4},
                   "buffers": {"out_ptr": {"base": 0, "size": 400}}}
        ex = explore_triton(read(TENSORLEAN, "grouped_tiles.py"), trigger, lanes=[[1, 72], [2, 0]])
        self.assertEqual(values(ex, 200), [(1,), (2,)])

    def test_reduction_matches_brute_force(self):
        """约简后得到的最终状态集合，与不约简、枚举全部交错得到的集合相同。"""
        cases = [(read(TRITON, "scatter_add.py"), self.scatter, [[0, 0], [0, 1]]),
                 (read(ROOT / "bugs" / "cases" / "race_inplace_stencil", "buggy.py"),
                  self.stencil, [[0, 1], [0, 2]]),
                 (read(ROOT / "bugs" / "cases" / "atomic_mixed", "buggy.py"),
                  dict(self.scatter, args={"n_elements": 4, "n_bins": 2},
                       buffers={"x_ptr": {"base": 0, "size": 4, "init": [1, 2, 3, 4]},
                                "idx_ptr": {"base": 100, "size": 4, "init": [0, 0, 1, 1]},
                                "out_ptr": {"base": 200, "size": 2}}),
                  [[0, 0], [0, 1]])]
        for source, trigger, lanes in cases:
            with self.subTest(lanes=lanes):
                reduced = explore_triton(source, trigger, lanes=lanes)
                brute = explore_triton(source, trigger, lanes=lanes, reduce=False)
                self.assertTrue(reduced.complete and brute.complete)
                self.assertEqual({state_key(s) for s in reduced.states},
                                 {state_key(s) for s in brute.states})
                self.assertLess(reduced.executions, brute.executions)

    def test_assert_failure_is_reported(self):
        trigger = {"args": {"n_elements": 300}, "grid": {"n_programs0": 3},
                   "buffers": {"x_ptr": {"base": 0, "size": 300, "init": "iota"},
                               "out_ptr": {"base": 1000, "size": 300}}}
        ex = explore_triton(read(TRITON, "oob.py"), trigger, lanes=[[2, 44]])
        self.assertEqual({f.kind for f in ex.failures}, {"assert"})
        self.assertEqual(ex.failures[0].unit, ("oob_kernel", (2, 44, 0, 0)))

    def test_budget_stops_early(self):
        ex = explore_triton(read(TRITON, "scatter_add.py"), self.scatter,
                            lanes=[[0, 0], [0, 1]], max_explored=3)
        self.assertFalse(ex.complete)

    def test_random_kernels_match_brute_force(self):
        """随机生成的小内核：约简后与不约简得到的最终状态集合相同。

        内核里的地址有的按 lane 错开、有的所有 lane 共用、有的依赖读进来的下标，
        所以两个 lane 的访存经常落在同一个地址上。
        """
        rng = random.Random(20261211)
        for case in range(24):
            n_lanes, n_ptrs, n_stmts = rng.choice([(2, 2, 5), (2, 3, 4), (3, 2, 2)])
            body, temps, stored, has_idx = [], [], set(), False
            for _ in range(rng.randint(2, n_stmts)):
                ptr = rng.randrange(n_ptrs)
                address = rng.choice(["offs", "0", "idx"] if has_idx else ["offs", "0"])
                if address == "idx":
                    body.append(f"    idx = tl.load(p{ptr}_ptr + offs)")
                    has_idx = True
                if ptr in stored:
                    name = f"t{len(temps)}"
                    body.append(f"    {name} = tl.load(p{ptr}_ptr + {address})")
                    temps.append(name)
                    continue
                stored.add(ptr)
                value = rng.choice(["offs", "1"] + [f"{t} + 1" for t in temps])
                body.append(f"    tl.store(p{ptr}_ptr + {address}, {value})")
            source = "\n".join([
                "import triton", "import triton.language as tl", "", "@triton.jit",
                f"def k({', '.join(f'p{i}_ptr' for i in range(n_ptrs))}, BLOCK: tl.constexpr):",
                '    """triton-fv', f"    const: BLOCK = {n_lanes}",
                *[f"    size: p{i}_ptr = {n_lanes}" for i in range(n_ptrs)],
                "    disjoint: " + " ".join(f"p{i}_ptr" for i in range(n_ptrs)), '    """',
                "    offs = tl.arange(0, BLOCK)", *body, ""])
            trigger = {"grid": {"n_programs0": 1},
                       "buffers": {f"p{i}_ptr": {"base": 10 * i, "size": n_lanes,
                                                 "init": [rng.randrange(n_lanes) for _ in range(n_lanes)]}
                                   for i in range(n_ptrs)}}
            lanes = [[0, i] for i in range(n_lanes)]
            with self.subTest(case=case, body=body):
                reduced = explore_triton(source, trigger, lanes=lanes, max_explored=50000)
                brute = explore_triton(source, trigger, lanes=lanes, reduce=False,
                                       max_explored=50000)
                self.assertTrue(reduced.complete, "约简后没有穷尽")
                self.assertTrue(brute.complete, "不约简没有穷尽")
                self.assertEqual({state_key(s) for s in reduced.states},
                                 {state_key(s) for s in brute.states})
                self.assertLessEqual(reduced.explored, brute.explored)


if __name__ == "__main__":
    unittest.main()
