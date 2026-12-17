"""Boogie++ 具体解释器与调度器：给定输入真正执行一遍，按固定顺序重放并发内核。"""
import math
import pathlib
import unittest
from fractions import Fraction

from boogiefv.boogie_parser import parse_boogie
from boogiefv.f32 import _f32
from boogiefv import verify_source
from boogiefv.interp import Interpreter, Map, StepLimit, default_value, run_text
from boogiefv.schedule import (SCHEDULES, ScheduleError, replay, run_python, run_triton,
                               same_state)

ROOT = pathlib.Path(__file__).parent.parent
TRITON = ROOT / "examples" / "triton"
TENSORLEAN = ROOT / "examples" / "tensorlean"
PYTHON = ROOT / "examples" / "python"


def read(directory, name):
    return (directory / name).read_text(encoding="utf-8")


def result(text, args):
    return run_text(text, args).env


class TestInterpreter(unittest.TestCase):
    def test_arithmetic_and_branch(self):
        env = result("""
            procedure f(x: int) returns (r: int)
            {
              var y: int;
              y := x div 3;
              if (y > 2) { r := y mod 2; } else { r := 0; }
            }
        """, {"x": 10})
        self.assertEqual(env["r"], 1)

    def test_euclidean_div_and_mod(self):
        """负数的 div / mod 与 SMT-LIB 一致：余数非负。"""
        env = result("""
            procedure f(x: int) returns (q: int, r: int)
            {
              q := x div 3;
              r := x mod 3;
            }
        """, {"x": -7})
        self.assertEqual((env["q"], env["r"]), (-3, 2))

    def test_while_loop(self):
        env = result("""
            procedure f(n: int) returns (s: int)
            {
              var i: int;
              i := 0;
              s := 0;
              while (i < n)
                invariant 0 <= i && i <= n;
              {
                s := s + i;
                i := i + 1;
              }
            }
        """, {"n": 5})
        self.assertEqual(env["s"], 10)

    def test_map_update_and_select(self):
        env = result("""
            procedure f(a: [int]int) returns (r: int)
            {
              a[0] := a[1] + 10;
              r := a[0] + a[7];
            }
        """, {"a": Map("int", 0, {1: 5})})
        self.assertEqual(env["r"], 15)
        self.assertEqual(env["a"], Map("int", 0, {0: 15, 1: 5}))   # 传进来的 map 不被改

    def test_nested_map_default(self):
        self.assertEqual(default_value("[int][int]int"), Map("[int]int", Map("int", 0)))

    def test_failed_assert_is_reported(self):
        outcome = run_text("""
            procedure f(x: int) returns (r: int)
            {
              assert x > 0;
              r := x;
            }
        """, {"x": -1})
        self.assertEqual([f.kind for f in outcome.failures], ["assert"])
        self.assertEqual(outcome.env["r"], -1)      # 断言失败后继续执行

    def test_precondition_and_postcondition(self):
        text = """
            procedure f(x: int) returns (r: int)
              requires x >= 0;
              ensures r > x;
            {
              r := x + 1;
            }
        """
        self.assertEqual(run_text(text, {"x": 3}).failures, [])
        self.assertEqual([f.kind for f in run_text(text, {"x": -1}).failures], ["precondition"])

    def test_bool_and_ite(self):
        env = result("""
            procedure f(x: int) returns (r: int)
            {
              var b: bool;
              b := x > 0;
              r := ite(b, 1, 2);
            }
        """, {"x": 0})
        self.assertIs(env["b"], False)
        self.assertEqual(env["r"], 2)

    def test_f32_arithmetic(self):
        """f32 的舍入：0.1 * 0.1 不等于 0.01，而 1/3 * 3 舍入回 1；inf - inf 是 NaN。"""
        outcome = run_text("""
            procedure f() returns (r: bool, t: bool, n: bool, s: bool)
            {
              var a: f32;
              var inf: f32;
              a := 0.1;
              inf := 1.0 / 0.0;
              r := a * a == 0.01;
              t := 1.0 / 3.0 * 3.0 == 1.0;
              n := isnan(inf - inf);
              s := samebits(inf - inf, inf - inf);
            }
        """, {})
        self.assertIs(outcome.env["r"], False)
        self.assertIs(outcome.env["t"], True)
        self.assertIs(outcome.env["n"], True)
        self.assertIs(outcome.env["s"], True)
        self.assertEqual(outcome.env["a"], _f32(Fraction(1, 10)))   # 0.1 取成 f32 之后的精确值
        self.assertTrue(math.isinf(outcome.env["inf"]))

    def test_call_and_old(self):
        outcome = run_text("""
            procedure double(x: int) returns (r: int)
              ensures r == 2 * x;
            {
              r := x + x;
            }

            procedure main(x: int) returns (r: int)
              ensures r == old(x) + 2 * x;
            {
              var t: int;
              call t := double(x);
              r := t + x;
            }
        """, {"x": 4}, proc="main")
        self.assertEqual(outcome.env["r"], 12)
        self.assertEqual(outcome.failures, [])

    def test_quantifier_is_unknown_not_a_failure(self):
        outcome = run_text("""
            procedure f(a: [int]int) returns (r: int)
              ensures forall i: int :: a[i] >= 0;
            {
              r := a[0];
            }
        """, {"a": Map("int", -1)})
        self.assertEqual(outcome.failures, [])
        self.assertEqual(len(outcome.unknown), 1)

    def test_bounded_quantifier_is_evaluated(self):
        """有界量词逐个求值：forall i :: 0 <= i && i < n ==> P 与 exists i :: 0 <= i && i < n && P。"""
        text = ("procedure f(a: [int]int, n: int) returns (r: int)\n"
                "  ensures forall i: int :: 0 <= i && i < n ==> a[i] >= 0;\n"
                "  ensures exists i: int :: 0 <= i && i < n && a[i] == 7;\n"
                "{ r := a[0]; }")
        outcome = run_text(text, {"a": Map("int", 0, {1: 7}), "n": 3})
        self.assertEqual(outcome.failures, [])
        self.assertEqual(outcome.unknown, [])
        self.assertNotIn("i", outcome.env)   # 绑定变量不留在环境里
        outcome = run_text(text, {"a": Map("int", -1, {1: 7}), "n": 3})
        self.assertEqual([f.kind for f in outcome.failures], ["postcondition"])
        outcome = run_text(text, {"a": Map("int", 0), "n": 3})
        self.assertEqual([f.kind for f in outcome.failures], ["postcondition"])

    def test_step_limit(self):
        with self.assertRaises(StepLimit):
            run_text("""
                procedure f(x: int) returns (r: int)
                {
                  while (x > 0)
                    invariant x > 0;
                  {
                    x := x + 1;
                  }
                  r := x;
                }
            """, {"x": 1}, step_limit=1000)

    def test_yields_before_every_memory_access(self):
        program = parse_boogie("""
            procedure f(a: [int]int) returns (r: int)
            {
              var i: int;
              i := a[0];
              i := i + a[1];
              a[2] := i;
              r := a[2];
            }
        """)
        gen = Interpreter(program).run_steps(program.procedures[0], {"a": Map("int", 0)})
        events = []
        try:
            while True:
                events.append(next(gen)[0])
        except StopIteration as stop:
            outcome = stop.value
        self.assertEqual(events, ["load", "load", "store", "load"])
        self.assertEqual(outcome.env["r"], 0)

    def test_missing_argument(self):
        with self.assertRaises(ValueError):
            run_text("procedure f(x: int) returns (r: int) { r := x; }", {})


BARRIER_INV = "    barrier: not mask or read(s_ptr, offsets) == old_read(x_ptr, offsets)\n"
TWO_PHASE = {"args": {"n_elements": 8}, "grid": {"n_programs0": 2},
             "buffers": {"x_ptr": {"base": 0, "size": 8, "init": "iota"},
                         "s_ptr": {"base": 100, "size": 8},
                         "out_ptr": {"base": 200, "size": 8}}}


class TestBarrierStatement(unittest.TestCase):
    """Boogie++ 的 barrier; 语句：验证时不起作用，具体执行时让出。"""

    TEXT = ("procedure f(n: int) returns (y: int)\n"
            "  requires n >= 0;\n"
            "  ensures y == n;\n"
            "{ y := 0; barrier; y := n; }")

    def test_interpreter_yields_at_the_barrier(self):
        program = parse_boogie(self.TEXT)
        gen = Interpreter(program).run_steps(program.procedures[-1], {"n": 3})
        self.assertEqual(next(gen), ("barrier", None, None))
        with self.assertRaises(StopIteration) as stop:
            next(gen)
        self.assertEqual(stop.exception.value.env["y"], 3)
        self.assertEqual(stop.exception.value.failures, [])

    def test_verification_ignores_the_barrier(self):
        self.assertEqual(verify_source(self.TEXT).status, "PASS")

    def test_unevaluable_precondition_is_assumed(self):
        """前条件是假设：具体执行求不了的部分（量词）按成立处理，不记为未检查。"""
        text = ("procedure f(n: int) returns (y: int)\n"
                "  requires forall i: int :: 0 <= i && i < n ==> i >= 0;\n"
                "  ensures y == n;\n"
                "{ y := n; }")
        outcome = run_text(text, {"n": 3})
        self.assertEqual(outcome.failures, [])
        self.assertEqual(outcome.unknown, [])


class TestSchedule(unittest.TestCase):
    """在触发数据上按固定调度执行 Triton 内核与 Python 函数。"""

    def setUp(self):
        self.tiles = {"args": {"M": 200}, "grid": {"n_programs0": 4},
                      "buffers": {"out_ptr": {"base": 0, "size": 400}}}
        self.scatter = {"args": {"n_elements": 4, "n_vocab": 3}, "grid": {"n_programs0": 1},
                        "buffers": {"x_ptr": {"base": 0, "size": 4, "init": [1, 2, 3, 4]},
                                    "idx_ptr": {"base": 100, "size": 4, "init": [0, 0, 1, 2]},
                                    "out_ptr": {"base": 200, "size": 3}}}

    def test_write_write_race_depends_on_order(self):
        """尾块写进下一组：正序时程序 2 后写，逆序时程序 1 后写。"""
        source = read(TENSORLEAN, "grouped_tiles.py")
        forward = run_triton(source, self.tiles, "sequential")
        backward = run_triton(source, self.tiles, "reverse")
        self.assertEqual(forward.failures, [])
        self.assertEqual(forward.state["mem"].get(200), 2)
        self.assertEqual(backward.state["mem"].get(200), 1)
        self.assertFalse(same_state(forward.state, backward.state))

    def test_fixed_kernel_is_order_independent(self):
        runs = replay("triton", read(TENSORLEAN, "grouped_tiles_fixed.py"), self.tiles)
        self.assertEqual(sorted(runs), sorted(SCHEDULES))
        for run in runs.values():
            self.assertEqual(run.failures, [])
            self.assertEqual(run.state["mem"].get(200), 2)
        self.assertTrue(all(same_state(run.state, runs["sequential"].state)
                            for run in runs.values()))

    def test_interleaving_loses_updates(self):
        """非原子 scatter：两个 lane 都读到旧值 0，交错时只留下后写的 2。"""
        source = read(TRITON, "scatter_add.py")
        sequential = run_triton(source, self.scatter, "sequential")
        interleaved = run_triton(source, self.scatter, "interleaved")
        self.assertEqual(sequential.state["mem"].get(200), 3)
        self.assertEqual(interleaved.state["mem"].get(200), 2)

    def test_atomic_old_value_is_read_on_replay(self):
        """验证时原子操作返回的旧值是无约束变量；重放时是当时内存里的值。"""
        source = ("import triton\nimport triton.language as tl\n\n\n@triton.jit\n"
                  "def k(x_ptr, out_ptr, n, BLOCK: tl.constexpr):\n"
                  '    """triton-fv\n    const: BLOCK = 2\n    size: x_ptr = n\n    size: out_ptr = n\n'
                  "    disjoint: x_ptr out_ptr\n    assumes: n >= 0\n    assumes: n <= n_programs0 * 2\n\"\"\"\n"
                  "    pid = tl.program_id(axis=0)\n"
                  "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
                  "    mask = offs < n\n"
                  "    x = tl.load(x_ptr + offs, mask=mask)\n"
                  "    old = tl.atomic_add(out_ptr + offs, x, mask=mask)\n"
                  "    tl.store(x_ptr + offs, old, mask=mask)\n")
        trigger = {"args": {"n": 2}, "grid": {"n_programs0": 1},
                   "buffers": {"x_ptr": {"base": 0, "size": 2, "init": [10, 20]},
                               "out_ptr": {"base": 100, "size": 2, "init": [1, 2]}}}
        run = run_triton(source, trigger, "sequential")
        self.assertEqual(run.failures, [])
        self.assertEqual([run.state["mem"].get(i) for i in range(2)], [1, 2])          # 读到的旧值
        self.assertEqual([run.state["mem"].get(100 + i) for i in range(2)], [11, 22])  # 原子加之后

    def test_atomic_add_is_not_interrupted(self):
        """tl.atomic_add 的读-改-写算一步：任何调度下都不丢更新。"""
        runs = replay("triton", read(TRITON, "atomic_scatter_add.py"), self.scatter)
        for run in runs.values():
            self.assertEqual([run.state["mem"].get(200 + i) for i in range(3)], [3, 3, 4])
            self.assertEqual(run.failures, [])

    def test_custom_order(self):
        """order 指定哪几个 lane、按什么顺序执行。"""
        # 地址 200 是程序 2 的第 0 个 lane 与程序 1 的第 72 个 lane（128 + 72）共写的
        source = read(TENSORLEAN, "grouped_tiles.py")
        trigger = dict(self.tiles, order=[[1, 72], [2, 0]])
        self.assertEqual(run_triton(source, trigger).state["mem"].get(200), 2)
        trigger = dict(self.tiles, order=[[2, 0], [1, 72]])
        self.assertEqual(run_triton(source, trigger).state["mem"].get(200), 1)

    def test_out_of_bounds_assert_on_trigger_data(self):
        source = read(TRITON, "oob.py")
        trigger = {"args": {"n_elements": 300}, "grid": {"n_programs0": 3},
                   "buffers": {"x_ptr": {"base": 0, "size": 300, "init": "iota"},
                               "out_ptr": {"base": 1000, "size": 300}}}
        run = run_triton(source, trigger)
        self.assertEqual({f.kind for f in run.failures}, {"assert"})
        self.assertEqual(run.failures[0].unit, ("oob_kernel", (2, 44, 0, 0)))

    def test_f32_nan_on_trigger_data(self):
        trigger = {"buffers": {"m_ptr": {"base": 0, "size": 16, "init": ["-inf", 1.0]},
                               "m_new_ptr": {"base": 100, "size": 16, "init": ["-inf", 1.0]},
                               "out_ptr": {"base": 200, "size": 16}}}
        run = run_triton(read(TENSORLEAN, "softmax_rescale.py"), trigger)
        self.assertEqual({f.kind for f in run.failures}, {"assert"})
        self.assertTrue(math.isnan(run.state["memf"].get(200)))

    def test_barrier_segments_run_in_phases(self):
        """带 barrier 的内核：同一个程序的 lane 先跑完第一段，都到齐后才开始第二段。"""
        runs = replay("triton", read(TRITON, "two_phase.py"), TWO_PHASE)
        for run in runs.values():
            self.assertEqual(run.failures, [])
            self.assertEqual([run.state["mem0"].get(100 + i) for i in range(8)], list(range(8)))
            # 第二段读的是右边邻居写的那一格：每个 tile 循环左移一位
            self.assertEqual([run.state["mem1"].get(200 + i) for i in range(8)],
                             [1, 2, 3, 0, 5, 6, 7, 4])
        self.assertTrue(all(same_state(run.state, runs["sequential"].state) for run in runs.values()))

    def test_wrong_barrier_invariant_fails_on_replay(self):
        source = read(TRITON, "two_phase.py").replace(
            BARRIER_INV, "    barrier: not mask or read(s_ptr, offsets) == old_read(x_ptr, offsets) + 1\n")
        run = run_triton(source, TWO_PHASE)
        self.assertEqual({f.kind for f in run.failures}, {"assert"})

    def test_missing_barrier_depends_on_order(self):
        forward = run_triton(read(TRITON, "two_phase_bug.py"), TWO_PHASE, "sequential")
        backward = run_triton(read(TRITON, "two_phase_bug.py"), TWO_PHASE, "reverse")
        self.assertFalse(same_state(forward.state, backward.state))

    def test_barrier_does_not_synchronize_programs(self):
        """barrier 只同步同一个程序里的 lane：第二段读别的程序写的地址时，结果取决于哪个程序先跑。"""
        source = read(TRITON, "two_phase.py").replace(
            "y = tl.load(s_ptr + pid * BLOCK + (lane + 1) % BLOCK, mask=mask)",
            "y = tl.load(s_ptr + (1 - pid) * BLOCK + lane, mask=mask)")
        forward = run_triton(source, TWO_PHASE, "sequential")
        backward = run_triton(source, TWO_PHASE, "reverse")
        # 正序：程序 0 先跑完两段，读 s[4..7] 时程序 1 还没写；逆序反过来
        self.assertEqual([forward.state["mem1"].get(200 + i) for i in range(8)],
                         [0, 0, 0, 0, 0, 1, 2, 3])
        self.assertEqual([backward.state["mem1"].get(200 + i) for i in range(8)],
                         [4, 5, 6, 7, 0, 0, 0, 0])

    def test_barrier_in_a_branch_replays_per_path(self):
        """分支里的 barrier：flag > 0 的程序过 barrier、读到邻居写的那一格；flag <= 0 的
        程序不过 barrier，只读到自己写的那一格。两种调度结果相同。"""
        source = read(TRITON, "branch_barrier.py")
        for flag, expected in ((1, [1, 2, 3, 0, 5, 6, 7, 4]), (0, list(range(8)))):
            trigger = dict(TWO_PHASE, args={"n_elements": 8, "flag": flag})
            runs = replay("triton", source, trigger)
            for run in runs.values():
                self.assertEqual(run.failures, [])
                self.assertEqual([run.state["mem0"].get(200 + i) for i in range(8)], expected)
            self.assertTrue(all(same_state(run.state, runs["sequential"].state)
                                for run in runs.values()))

    def test_barrier_in_a_loop_replays_per_iteration(self):
        """循环体里的 barrier：每轮过 barrier，值在同一个程序的 lane 之间逐轮轮转。"""
        trigger = dict(TWO_PHASE, args={"n_elements": 8, "STEPS": 2})
        runs = replay("triton", read(TRITON, "loop_barrier.py"), trigger)
        for run in runs.values():
            self.assertEqual(run.failures, [])
            self.assertEqual([run.state["mem0"].get(200 + i) for i in range(8)],
                             [4, 5, 2, 3, 8, 9, 6, 7])
        self.assertTrue(all(same_state(run.state, runs["sequential"].state) for run in runs.values()))

    def test_missing_trigger_data(self):
        with self.assertRaises(ScheduleError):
            run_triton(read(TRITON, "vector_add.py"), {"args": {"n_elements": 4}})

    def test_python_replay(self):
        run = run_python(read(PYTHON, "index_oob.py"), {"args": {"a": [3, 5]}})
        self.assertEqual([f.kind for f in run.failures][0], "assert")
        run = run_python(read(PYTHON, "sum_to.py"), {"args": {"n": 5}})
        self.assertEqual(run.failures, [])
        self.assertEqual(run.state["result"], 10)

    def test_non_termination_hits_step_limit(self):
        run = run_python(read(PYTHON, "grow_forever.py"), {"args": {"x": 3}}, step_limit=5000)
        self.assertTrue(run.diverged)


if __name__ == "__main__":
    unittest.main()
