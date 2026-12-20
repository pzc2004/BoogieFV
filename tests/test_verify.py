import pathlib
import unittest

from boogiefv import format_report, verify_source
from boogiefv.interp import run_text
from boogiefv.ast_nodes import BinOp, Cmp, Num, Quantifier, Var, subst
from boogiefv.parser import ParseError

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples" / "boogie"


def verify_example(name):
    return verify_source((EXAMPLES / name).read_text(encoding="utf-8"))


class TestCore(unittest.TestCase):
    def test_abs(self):
        self.assertEqual(verify_example("abs.bpl").status, "PASS")

    def test_scale(self):
        self.assertEqual(verify_example("scale.bpl").status, "PASS")

    def test_hw14_loop(self):
        # 符号执行有限展开只能 unknown 的程序，带不变式可证
        self.assertEqual(verify_example("hw14.bpl").status, "PASS")

    def test_double_with_multiple_invariants(self):
        self.assertEqual(verify_example("double.bpl").status, "PASS")

    def test_nonlinear(self):
        # Z3 的 nlsat 能证明 x*x >= 0
        self.assertEqual(verify_example("nonlinear.bpl").status, "PASS")

    def test_offbyone_reachable_counterexample(self):
        report = verify_example("offbyone.bpl")
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "exit")
        ce = failed[0].counterexample
        # 反例满足前条件 n >= 0，且确实违反退出 VC
        self.assertGreaterEqual(ce["n"], 0)
        self.assertEqual(ce["i"], ce["n"] + 1)
        self.assertEqual(ce["y"], 2 * ce["i"])

    def test_assume_and_havoc(self):
        self.assertEqual(verify_example("assume-havoc.bpl").status, "PASS")

    def test_implication(self):
        src = ("procedure imply(x: int) returns (y: int)\n"
               "  requires x > 0;\n"
               "  ensures y > 0 ==> y >= 0;\n"
               "{ y := x; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_assert_violation(self):
        src = ("procedure f(x: int) returns (y: int)\n"
               "  requires x > 0;\n"
               "  ensures true;\n"
               "{ assert x < 0; y := x; }")
        report = verify_source(src)
        self.assertEqual(report.status, "FAIL")
        ce = [r for r in report.results if r.status == "invalid"][0].counterexample
        self.assertGreater(ce["x"], 0)

    def test_nested_parens_backtracking(self):
        # (x + 1) * 2 > 0 中括号里是算术表达式，测试解析回退
        src = ("procedure f(x: int) returns (y: int)\n"
               "  requires (x + 1) * 2 > 0;\n"
               "  ensures y >= -1;\n"
               "{ y := x; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_boolean_parens(self):
        src = ("procedure f(x: int, y: int) returns (z: int)\n"
               "  requires true;\n"
               "  ensures z >= 0;\n"
               "{ if ((x > 0) && (y > 0)) { z := 1; } else { z := 0; } }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_div_and_mod(self):
        src = ("procedure split(n: int) returns (q: int, r: int)\n"
               "  requires n >= 0;\n"
               "  ensures q * 4 + r == n;\n"
               "  ensures 0 <= r && r < 4;\n"
               "{ q := n div 4; r := n mod 4; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_div_wrong_divisor_fails(self):
        src = ("procedure split(n: int) returns (q: int, r: int)\n"
               "  requires n >= 0;\n"
               "  ensures q * 4 + r == n;\n"
               "{ q := n div 8; r := n mod 4; }")
        self.assertEqual(verify_source(src).status, "FAIL")

    def test_bv32_wraps(self):
        self.assertEqual(verify_example("wrap.bpl").status, "PASS")

    def test_bv_widths(self):
        for bits, top in ((8, 127), (16, 32767), (64, 9223372036854775807)):
            src = (f"procedure f(x: bv{bits}) returns (y: bv{bits})\n"
                   f"  requires x == {top};\n"
                   f"  ensures y == {-(top + 1)};\n"
                   "{ y := x + 1; }")
            with self.subTest(bits=bits):
                self.assertEqual(verify_source(src).status, "PASS")

    def test_bv_literal_out_of_range_rejected(self):
        src = ("procedure f(x: bv8) returns (y: bv8)\n"
               "  requires x == 128;\n"
               "  ensures true;\n"
               "{ y := x; }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_bv_width_mismatch_rejected(self):
        src = ("procedure f(x: bv8, y: bv16) returns (z: bv16)\n"
               "  requires true;\n"
               "  ensures true;\n"
               "{ z := x + y; }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_bv32_signed_comparison(self):
        src = ("procedure f(x: bv32) returns (y: bv32)\n"
               "  requires x == -1;\n"
               "  ensures y == 1;\n"
               "{ if (x < 0) { y := 1; } else { y := 0; } }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_bv32_counterexample_is_signed(self):
        src = ("procedure f(x: bv32) returns (y: bv32)\n"
               "  requires true;\n"
               "  ensures y > x;\n"
               "{ y := x + 1; }")
        report = verify_source(src)
        self.assertEqual(report.status, "FAIL")
        ce = report.results[0].counterexample
        # y 在 wp 里被代换成 x + 1，反例里只有 x：最大 int32 加一回绕成最小值
        self.assertEqual(ce["x"], 2147483647)

    def test_bv32_map(self):
        src = ("procedure f(a: [bv32]bv32) returns (y: bv32)\n"
               "  requires a[0] == 1;\n"
               "  ensures y == 2;\n"
               "{ y := a[0] + 1; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_bv32_misuse_rejected(self):
        cases = [
            ("procedure f(x: bv32, n: int) returns (y: bv32)\n"
             "  requires true;\n  ensures true;\n{ y := x + n; }"),            # int 与 bv32 混用
            ("procedure f(x: bv32) returns (y: bv32)\n"
             "  requires true;\n  ensures true;\n{ y := x div 2; }"),           # bv32 不支持 div
            ("procedure f(x: bv32) returns (y: bv32)\n"
             "  requires x == 2147483648;\n  ensures true;\n{ y := x; }"),      # 字面量超出 int32
            ("procedure f(x: bv32) returns (y: int)\n"
             "  requires true;\n  ensures true;\n{ y := x; }"),                 # 赋给 int
        ]
        for src in cases:
            with self.assertRaises(ParseError):
                verify_source(src)

    def test_calls_are_verified_by_contract(self):
        report = verify_example("calls.bpl")
        self.assertEqual(report.status, "PASS")
        self.assertEqual([r.vc.description.split("]")[0] + "]" for r in report.results],
                         ["[abs]", "[clamp]", "[main]"])

    def test_broken_callee_fails_in_the_callee(self):
        src = (EXAMPLES / "calls.bpl").read_text(encoding="utf-8").replace("r := -n;", "r := n;")
        report = verify_source(src)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertTrue(failed[0].vc.description.startswith("[abs]"))

    def test_globals_modifies_and_old(self):
        report = verify_example("globals.bpl")
        self.assertEqual(report.status, "PASS")

    def test_broken_modifies_contract_fails_in_the_callee(self):
        src = (EXAMPLES / "globals.bpl").read_text(encoding="utf-8").replace(
            "counter := counter + 1;", "counter := counter + 2;")
        report = verify_source(src)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertTrue(failed[0].vc.description.startswith("[bump]"))

    def test_caller_sees_only_the_callee_contract(self):
        # bump 的契约是"加一"，调用两次后 counter == 2；把入口的后条件写成 3 就证不出来
        src = (EXAMPLES / "globals.bpl").read_text(encoding="utf-8").replace(
            "ensures counter == 2 && table[0] == 5 && y == 2;", "ensures counter == 3;")
        report = verify_source(src)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertTrue(failed[0].vc.description.startswith("[main]"))
        self.assertEqual(failed[0].counterexample["counter"], 0)

    def test_calls_rejected(self):
        calls = (EXAMPLES / "calls.bpl").read_text(encoding="utf-8")
        globals_ = (EXAMPLES / "globals.bpl").read_text(encoding="utf-8")
        cases = {
            "修改全局变量却没写 modifies": globals_.replace("  modifies counter;\n", ""),
            "调用方不允许被调用方修改的全局变量": globals_.replace(
                "procedure main() returns (y: int)\n",
                "procedure twice() returns ()\n  requires true;\n"
                "  ensures counter == old(counter) + 2;\n"
                "{ call bump(); call bump(); }\n\nprocedure main() returns (y: int)\n"),
            "递归": ("procedure f(n: int) returns (r: int)\n  requires true;\n  ensures true;\n"
                     "{ call r := f(n); }\n\n"
                     "procedure main() returns (y: int)\n  requires true;\n  ensures true;\n{ y := 1; }\n"),
            "old 出现在 requires": ("procedure f(n: int) returns (r: int)\n  requires old(n) > 0;\n"
                                    "  ensures true;\n{ r := n; }\n"),
            "调用未定义的过程": ("procedure main() returns (y: int)\n  requires true;\n  ensures true;\n"
                                 "{ call y := g(1); }\n"),
            "实参个数不对": calls.replace("call a := abs(n);", "call a := abs(n, n);"),
            "返回值个数不对": calls.replace("call a := abs(n);", "call abs(n);"),
        }
        for name, src in cases.items():
            with self.subTest(name), self.assertRaises(ParseError):
                verify_source(src)

    def test_bool_variable(self):
        src = ("procedure f(n: int) returns (b: bool)\n"
               "  requires n > 0;\n"
               "  ensures b;\n"
               "{ var t: bool; t := n > 0; b := t; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_bool_in_condition(self):
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires n >= 0;\n"
               "  ensures y >= 0;\n"
               "{ var p: bool; p := n >= 0; if (p) { y := 1; } else { y := -1; } }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_bool_equality(self):
        src = ("procedure f(n: int) returns (b: bool)\n"
               "  requires true;\n"
               "  ensures b == (n > 0);\n"
               "  ensures b != (n <= 0);\n"
               "{ b := n > 0; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_bool_wrong_value_fails(self):
        src = ("procedure f(n: int) returns (b: bool)\n"
               "  requires n > 0;\n"
               "  ensures !b;\n"
               "{ b := n > 0; }")
        report = verify_source(src)
        self.assertEqual(report.status, "FAIL")
        self.assertGreater(report.results[0].counterexample["n"], 0)

    def test_bool_havoc(self):
        src = ("procedure f() returns (b: bool)\n"
               "  requires true;\n"
               "  ensures b || !b;\n"
               "{ havoc b; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_bool_loop_condition(self):
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires n >= 0;\n"
               "  ensures y == n;\n"
               "{ var i: int; var go: bool;\n"
               "  i := 0; go := i < n;\n"
               "  while (go)\n"
               "    invariant 0 <= i && i <= n;\n"
               "    invariant go == (i < n);\n"
               "  { i := i + 1; go := i < n; }\n"
               "  y := i; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_bool_in_arithmetic_rejected(self):
        for body in ("{ y := b + 1; }", "{ y := b; }", "{ if (b == 1) { y := 1; } else { y := 0; } }"):
            src = ("procedure f(b: bool) returns (y: int)\n"
                   "  requires true;\n"
                   "  ensures true;\n" + body)
            with self.assertRaises(ParseError):
                verify_source(src)

    def test_bool_ordered_comparison_rejected(self):
        src = ("procedure f(a: bool, b: bool) returns (y: int)\n"
               "  requires true;\n"
               "  ensures true;\n"
               "{ if (a < b) { y := 1; } else { y := 0; } }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_int_used_as_bool_rejected(self):
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires true;\n"
               "  ensures true;\n"
               "{ if (n) { y := 1; } else { y := 0; } }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_mixed_parentheses(self):
        src = ("procedure f(x: int, y: int, z: int) returns (r: int)\n"
               "  requires ((x + 1) * 2 < y) && (y != (z - 3));\n"
               "  requires (x + y) * 2 == 2 * x + 2 * y;\n"
               "  ensures r == x;\n"
               "{ r := x; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_arithmetic_or_boolean_misuse_rejected(self):
        for cond in ("(x < y) + 1 == 2", "(x + y) && (x < y)", "!(x + y)", "(x < y) < (y < x)"):
            src = ("procedure f(x: int, y: int) returns (r: int)\n"
                   f"  requires {cond};\n"
                   "  ensures true;\n"
                   "{ r := x; }")
            with self.assertRaises(ParseError):
                verify_source(src)

    def test_map_counterexample_is_structured(self):
        src = ("procedure f(a: [int]int, n: int) returns (b: [int]int)\n"
               "  requires n == 3;\n"
               "  ensures b[1] == a[1] + 1;\n"
               "{ b[1] := a[1]; }")
        report = verify_source(src)
        self.assertEqual(report.status, "FAIL")
        ce = report.results[0].counterexample
        self.assertIsInstance(ce["a"], dict)
        self.assertIsInstance(ce["b"], dict)
        self.assertIsInstance(ce["a"]["else"], int)
        # 模型满足 b[1] = a[1]，因而不满足后条件（下标 1 可能落在默认值上）
        self.assertEqual(ce["b"].get("1", ce["b"]["else"]), ce["a"].get("1", ce["a"]["else"]))

    def test_symbolic_divisor_rejected(self):
        src = ("procedure half(n: int, d: int) returns (q: int)\n"
               "  requires d > 0;\n"
               "  ensures true;\n"
               "{ q := n div d; }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_nonpositive_divisor_rejected(self):
        for divisor in ("0", "-2"):
            src = ("procedure half(n: int) returns (q: int)\n"
                   "  requires true;\n"
                   "  ensures true;\n"
                   f"{{ q := n div {divisor}; }}")
            with self.assertRaises(ParseError):
                verify_source(src)

    def test_while_without_invariant_rejected(self):
        src = ("procedure f(x: int)\n"
               "  requires x >= 0;\n"
               "  ensures x == 0;\n"
               "{ while (x > 0) { x := x - 1; } }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_skip(self):
        src = ("procedure f(x: int)\n"
               "  requires x == 1;\n"
               "  ensures x == 1;\n"
               "{ skip; }")
        self.assertEqual(verify_source(src).status, "PASS")


class TestRobustness(unittest.TestCase):
    def test_undeclared_variable_rejected(self):
        src = ("procedure f(x: int) returns (y: int)\n"
               "  requires x >= 0;\n"
               "  ensures y == z;\n"
               "{ y := z; }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_bool_assignment_rejected(self):
        src = ("procedure f(x: int) returns (y: int)\n"
               "  requires x >= 0;\n"
               "  ensures y == 1;\n"
               "{ var b: bool; b := 1; y := 1; }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_unsupported_map_types_rejected(self):
        cases = [
            "{ var a: [bool]int; }",                 # 键类型只支持 int
            "{ var b: [int]bool; }",                 # 值类型只支持 int
            "{ var c: [int]int; c := 1; }",          # 整图赋值类型不匹配
            "{ var d: [int]int; d[true] := 1; }",    # 下标不是 int（解析阶段就拒绝）
        ]
        for body in cases:
            src = ("procedure f(x: int) returns (y: int)\n"
                   "  requires x >= 0;\n"
                   "  ensures y == 1;\n" + body + "\n y := 1; }")
            with self.subTest(body=body), self.assertRaises(ParseError):
                verify_source(src)

    def test_modifies_must_name_a_global(self):
        src = ("procedure f(x: int) returns (y: int)\n"
               "  requires x >= 0;\n"
               "  ensures y == 1;\n"
               "  modifies x;\n"
               "{ y := 1; }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_quantifier_shadow_rejected(self):
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires n >= 0;\n"
               "  ensures forall n: int :: n >= 0;\n"
               "{ y := 1; }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_imp_syntax_rejected(self):
        with self.assertRaises(ParseError):
            verify_source("pre x >= 0;\ny = x;\npost y >= 0;")

    def test_json_schema_and_source_line(self):
        report = verify_example("offbyone.bpl")
        data = report.to_dict()
        self.assertTrue(data["spec_version"].startswith("sha256:"))
        failed = [r for r in data["results"] if r["status"] == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["vc_kind"], "exit")
        self.assertGreater(failed[0]["line"], 0)
        self.assertTrue(failed[0]["precondition_satisfied"])
        self.assertEqual(failed[0]["counterexample"], {"i": 1, "n": 0, "y": 2})

    def test_counterexample_precondition_label(self):
        src = ("procedure f(n: int)\n"
               "  requires n == 0;\n"
               "  ensures true;\n"
               "{ var i: int; i := 0;\n"
               "  while (i < n)\n"
               "    invariant i >= 0;\n"
               "  { i := i - 100; } }")
        report = verify_source(src)
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "preserve")
        self.assertFalse(failed[0].precondition_satisfied)

    def test_unreachable_counterexamples_are_summarized(self):
        """顶层结论里点明有失败落在不可达的状态上，并给出"加强不变式或前条件"的提示。"""
        src = ("procedure f(n: int)\n"
               "  requires n == 0;\n"
               "  ensures true;\n"
               "{ var i: int; i := 0;\n"
               "  while (i < n)\n"
               "    invariant i >= 0;\n"
               "  { i := i - 100; } }")
        report = verify_source(src)
        self.assertEqual(len(report.unreachable), 1)
        self.assertEqual(report.to_dict()["unreachable"], 1)
        text = format_report(report)
        self.assertIn("1 条失败的反例不满足过程的前条件", text)
        self.assertIn("加强循环不变式或前条件", text)
        good = verify_source(src.replace("invariant i >= 0;", "invariant i >= 0 && n == 0;"))
        self.assertEqual(good.status, "PASS")
        self.assertEqual(good.unreachable, [])

    def test_valid_invariant_for_same_program(self):
        src = ("procedure f(n: int)\n"
               "  requires n == 0;\n"
               "  ensures true;\n"
               "{ var i: int; i := 0;\n"
               "  while (i < n)\n"
               "    invariant n == 0;\n"
               "  { i := i - 100; } }")
        self.assertEqual(verify_source(src).status, "PASS")


class TestMapsAndQuantifiers(unittest.TestCase):
    def test_select_store_and_frame(self):
        self.assertEqual(verify_example("array_store.bpl").status, "PASS")

    def test_nested_map_update(self):
        src = ("procedure f(m: [int][int]int)\n"
               "  ensures m[0][1] == 5;\n"
               "{ m[0][1] := 5; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_loop_with_quantified_invariant(self):
        self.assertEqual(verify_example("array_fill.bpl").status, "PASS")

    def test_wrong_value_fails_with_counterexample(self):
        report = verify_example("array_fill_bug.bpl")
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "preserve")
        self.assertTrue(failed[0].precondition_satisfied)
        self.assertIn("a", failed[0].counterexample)
        self.assertEqual(failed[0].counterexample["n"], 1)

    def test_quantified_spec_preserved(self):
        self.assertEqual(verify_example("quantifier.bpl").status, "PASS")

    def test_exists_quantifier(self):
        src = ("procedure f(a: [int]int, n: int)\n"
               "  requires exists i: int :: 0 <= i && i < n && a[i] == 0;\n"
               "  ensures exists i: int :: 0 <= i && i < n && a[i] == 0;\n"
               "{ }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_substitution_avoids_capture(self):
        # forall y :: y == x 中把 x 换成 y + 1，必须先给绑定的 y 改名
        post = Quantifier("forall", [("y", "int")], Cmp("==", Var("y"), Var("x")))
        result = subst(post, "x", BinOp("+", Var("y"), Num(1)))
        self.assertNotEqual(result.vars[0][0], "y")
        self.assertEqual(result.body.left.name, result.vars[0][0])
        self.assertEqual(result.body.right, BinOp("+", Var("y"), Num(1)))

    def test_substitution_skips_bound_variable(self):
        post = Quantifier("forall", [("x", "int")], Cmp(">=", Var("x"), Num(0)))
        self.assertIs(subst(post, "x", Num(1)), post)

    def test_havoc_fresh_name_is_deterministic(self):
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires n >= 0;\n"
               "  ensures y >= 0;\n"
               "{ havoc y; assume y >= 0; }")
        first = verify_source(src).to_dict()
        second = verify_source(src).to_dict()
        self.assertEqual(first, second)


class TestFloat(unittest.TestCase):
    """f32：IEEE 754 单精度，+ - * / 就近舍入，比较遇 NaN 为假。"""

    def verify(self, clauses, body, params="x: f32, y: f32", returns="r: f32"):
        head = f"procedure f({params}) returns ({returns})\n"
        return verify_source(head + "".join(f"  {c}\n" for c in clauses) + "{ " + body + " }")

    def failed(self, report):
        return [r for r in report.results if r.status == "invalid"]

    def test_nonnegative_sum_stays_nonnegative(self):
        report = self.verify(["requires x >= 0.0 && y >= 0.0;", "ensures r >= 0.0;"], "r := x + y;")
        self.assertEqual(report.status, "PASS")

    def test_nan_input_breaks_the_bound(self):
        # r == r 只在 r 是 NaN 时不成立，所以反例只能是 NaN
        report = self.verify(["ensures r == r;"], "r := x;")
        self.assertEqual(report.status, "FAIL")
        failed = self.failed(report)[0]
        self.assertEqual(failed.counterexample["x"], "NaN")
        self.assertTrue(failed.precondition_satisfied)
        report = self.verify(["ensures r >= 0.0;"], "r := x;")
        self.assertEqual(report.status, "FAIL")

    def test_rounding_breaks_exact_equality(self):
        # 实数里 (x + y) - y == x，浮点里不成立
        report = self.verify(["ensures r == x;"], "r := (x + y) - y;")
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(self.failed(report)[0].precondition_satisfied)

    def test_exact_operations(self):
        clauses = ["requires !isnan(x);", "ensures r == x;"]
        for body in ("r := x * 1.0;", "r := x + 0.0;", "r := x - 0.0;"):
            with self.subTest(body):
                self.assertEqual(self.verify(clauses, body).status, "PASS")
        # 取负：-x + x 精确等于 0（x 有限时）
        clauses = ["requires isfinite(x);", "ensures r + x == 0.0;"]
        self.assertEqual(self.verify(clauses, "r := -x;").status, "PASS")
        self.assertEqual(self.verify(clauses, "r := 0.0 - x;").status, "PASS")
        # NaN 参与 == 一律为假：r == x 不成立
        self.assertEqual(self.verify(["ensures r == x;"], "r := x * 1.0;").status, "FAIL")

    def test_literals_are_rounded_to_single_precision(self):
        # 2^24 + 1 在单精度里舍入回 2^24：按 f32 建模才成立，按实数建模则不成立
        self.assertEqual(self.verify(["requires x == 16777216.0;", "ensures r == x;"],
                                     "r := x + 1.0;").status, "PASS")
        self.assertEqual(self.verify(["ensures r == 1.5e-3;"], "r := 0.0015;").status, "PASS")
        self.assertEqual(self.verify(["ensures r == 2.0;"], "r := 1.5 + 0.5;").status, "PASS")
        self.assertEqual(self.verify(["ensures r == 0.1;"], "r := 0.1;").status, "PASS")

    def test_overflow_to_infinity(self):
        clauses = ["requires x >= 0.0 && x <= 1e38;", "ensures isfinite(r);"]
        report = self.verify(clauses, "r := x * 10.0;")
        self.assertEqual(report.status, "FAIL")
        self.assertGreater(float(self.failed(report)[0].counterexample["x"]), 1e37)
        clauses = ["requires x >= -1e18 && x <= 1e18 && y >= -1e18 && y <= 1e18;",
                   "ensures isfinite(r);"]
        self.assertEqual(self.verify(clauses, "r := x * y;").status, "PASS")

    def test_nan_and_infinity_predicates(self):
        clauses = ["ensures isnan(x) ==> isnan(r);", "ensures isinf(x) && y == 1.0 ==> isinf(r);"]
        self.assertEqual(self.verify(clauses, "r := x / y;").status, "PASS")
        # 0.0 / 0.0 也是 NaN：只说"r 是 NaN 时 x 也是 NaN"不成立
        report = self.verify(["ensures isnan(r) ==> isnan(x);"], "r := x / y;")
        self.assertEqual(report.status, "FAIL")
        self.assertTrue(self.failed(report)[0].precondition_satisfied)
        report = self.verify(["ensures !isnan(r);"], "r := x + y;")
        self.assertEqual(report.status, "FAIL")

    def test_map_of_floats(self):
        src = ("procedure f()\n"
               "  ensures a[0] == 1.5 && a[1] == -0.25 && a[2] == a[0] * 2.0;\n"
               "{ var a: [int]f32; a[0] := 1.5; a[1] := -0.25; a[2] := 3.0; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_loop_accumulates_floats(self):
        # 每次加 0.5，加到 4.0 就不再加：s 始终落在 [0, 4]
        src = ("procedure f(n: int) returns (s: f32)\n"
               "  requires n >= 0 && n <= 8;\n"
               "  ensures s >= 0.0 && s <= 4.0;\n"
               "{ var i: int; s := 0.0; i := 0;\n"
               "  while (i < n)\n"
               "    invariant 0 <= i && i <= n;\n"
               "    invariant s >= 0.0 && s <= 4.0;\n"
               "  { if (s + 0.5 <= 4.0) { s := s + 0.5; } i := i + 1; } }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_call_and_old_with_floats(self):
        src = ("procedure g(a: f32) returns (b: f32)\n"
               "  requires a >= 0.0;\n"
               "  ensures b >= a;\n"
               "{ b := a * 2.0; }\n"
               "procedure f(x: f32) returns (r: f32)\n"
               "  requires x >= 0.0;\n"
               "  ensures r >= old(x);\n"
               "{ var t: f32; call t := g(x); r := t; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_float_example(self):
        self.assertEqual(verify_example("floats.bpl").status, "PASS")

    def test_samebits_is_reflexive_even_for_nan(self):
        # == 对 NaN 不自反，samebits 自反：值没被改过要用 samebits
        report = self.verify(["ensures samebits(r, x);"], "r := x;")
        self.assertEqual(report.status, "PASS")
        report = self.verify(["ensures r == x;"], "r := x;")
        self.assertEqual(report.status, "FAIL")
        report = self.verify(["ensures !samebits(r, x);"], "r := x;")
        self.assertEqual(report.status, "FAIL")
        with self.assertRaises(ParseError):
            self.verify(["ensures samebits(r, 1);"], "r := x;")

    def test_type_errors(self):
        cases = {
            "int 与 f32 混用": ("ensures r == x;", "r := x + 1;"),
            "整数字面量比较": ("ensures r == 1;", "r := x;"),
            "f32 用 div": ("ensures r == x;", "r := x div 2.0;"),
            "f32 用 mod": ("ensures r == x;", "r := x mod 2.0;"),
            "int 用 /": ("ensures n >= 0;", "n := n / 2;", "n: int"),
            "isnan 用在 int 上": ("ensures isnan(n);", "r := x;", "x: f32, n: int"),
            "isfinite 用在 int 上": ("ensures isfinite(n);", "r := x;", "x: f32, n: int"),
        }
        for name, case in cases.items():
            with self.subTest(name), self.assertRaises(ParseError):
                self.verify(case[0], case[1], params=case[2] if len(case) > 2 else "x: f32, y: f32")

    def test_declaration_errors(self):
        cases = {
            "map 的键是 f32": "procedure f(a: [f32]int) returns () { }",
            "map 的值是 f64": "procedure f(a: [int]f64) returns () { }",
            "未知类型": "procedure f(a: f64) returns () { }",
            "int 变量赋浮点": "procedure f() returns () { var n: int; n := 1.5; }",
        }
        for name, src in cases.items():
            with self.subTest(name), self.assertRaises(ParseError):
                verify_source(src)


class TestIte(unittest.TestCase):
    """ite(c, a, b)：算术表达式里的条件选择。"""

    def verify(self, clauses, body, params="x: f32, y: f32", returns="r: f32"):
        head = f"procedure f({params}) returns ({returns})\n"
        return verify_source(head + "".join(f"  {c}\n" for c in clauses) + "{ " + body + " }")

    def test_ite(self):
        src = ("procedure f(x: int) returns (r: int)\n"
               "  requires x >= 0;\n"
               "  ensures r >= 0 && (x > 0 ==> r == x) && (x <= 0 ==> r == 0);\n"
               "{ r := ite(x > 0, x, 0); }")
        self.assertEqual(verify_source(src).status, "PASS")
        src = ("procedure f(x: int) returns (r: int)\n"
               "  requires true;\n"
               "  ensures r == x;\n"
               "{ r := ite(x > 0, x, 0); }")
        self.assertEqual(verify_source(src).status, "FAIL")

    def test_ite_with_old_and_bool_variable(self):
        src = ("procedure f(x: int, b: bool) returns (r: int)\n"
               "  requires true;\n"
               "  ensures r == ite(old(x) < 0 || b, 1, 2);\n"
               "{ r := ite(x < 0 || b, 1, 2); x := 5; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_ite_in_loop_and_map(self):
        src = ("procedure f(a: [int]int, n: int) returns (s: int)\n"
               "  requires n >= 0 && n <= 8;\n"
               "  ensures s >= 0;\n"
               "{ var i: int; i := 0; s := 0;\n"
               "  while (i < n)\n"
               "    invariant 0 <= i && i <= n;\n"
               "    invariant s >= 0;\n"
               "  { s := s + ite(a[i] > 0, a[i], 0); i := i + 1; } }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_float_ite(self):
        report = self.verify(["requires x >= 0.0;", "ensures r >= 0.0;"],
                             "r := ite(x > 0.0, x, 0.0);")
        self.assertEqual(report.status, "PASS")

    def test_type_errors(self):
        for cond, then, other in (("x", "1", "2"), ("x > 0", "1", "1.5"), ("x > 0", "x", "true")):
            with self.subTest(cond=cond, then=then), self.assertRaises(ParseError):
                self.verify(["ensures r == x;"], f"r := ite({cond}, {then}, {other});")


class TestFunctions(unittest.TestCase):
    """未解释函数与公理：function f(...): T;  axiom forall ... :: P;"""

    SUM = ("function sum(m: [int]int, lo: int, hi: int): int;\n"
           "function sum1(m: [int]int, lo: int, hi: int): int;\n"
           "axiom forall m: [int]int, lo: int :: sum(m, lo, lo) == 0;\n"
           "axiom forall m: [int]int, lo: int, hi: int ::"
           " lo < hi ==> sum(m, lo, hi) == sum1(m, lo, hi - 1) + m[hi - 1];\n")

    def loop(self, body="s := s + a[i];"):
        return self.SUM + (
            "procedure total(a: [int]int, n: int) returns (s: int)\n"
            "  requires n >= 0 && n <= 8;\n"
            "  ensures s == sum(a, 0, n);\n"
            "{ var i: int; i := 0; s := 0;\n"
            "  while (i < n)\n"
            "    invariant 0 <= i && i <= n;\n"
            "    invariant s == sum(a, 0, i);\n"
            f"  {{ assume sum1(a, 0, i) == sum(a, 0, i); {body} i := i + 1; }} }}")

    def test_sum_loop(self):
        self.assertEqual(verify_source(self.loop()).status, "PASS")
        self.assertEqual(verify_example("ghost_sum.bpl").status, "PASS")

    def test_wrong_accumulation_fails(self):
        report = verify_source(self.loop("s := s + a[i] + 1;"))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "preserve")   # 不变式 s == sum(a, 0, i) 保持不住
        self.assertTrue(failed[0].precondition_satisfied)

    def test_axiom_is_a_premise(self):
        # 去掉公理之后不变式保持不住：公理是每条 VC 的前提
        report = verify_source(self.loop().replace(
            "axiom forall m: [int]int, lo: int, hi: int ::"
            " lo < hi ==> sum(m, lo, hi) == sum1(m, lo, hi - 1) + m[hi - 1];\n", ""))
        self.assertEqual(report.status, "FAIL")

    def test_function_in_callee_and_caller(self):
        src = self.SUM + (
            "procedure part(a: [int]int, n: int) returns (s: int)\n"
            "  requires n >= 0 && n <= 8;\n"
            "  ensures s == sum(a, 0, n);\n"
            "{ s := sum(a, 0, n); }\n"
            "procedure main(a: [int]int) returns (t: int)\n"
            "  requires true;\n"
            "  ensures t == sum(a, 0, 4) + sum(a, 0, 8);\n"
            "{ var p: int; var q: int; call p := part(a, 4); call q := part(a, 8); t := p + q; }")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_rejected(self):
        cases = {
            "未声明的函数": "procedure f() returns (r: int) ensures r == g(1); { r := 0; }",
            "参数个数不对": self.SUM + "procedure f() returns (r: int) ensures r == sum(0); { r := 0; }",
            "参数类型不对": self.SUM + "procedure f(b: bool) returns (r: int)"
                                  " ensures r == sum(b, 0, 1); { r := 0; }",
            "非 bool 的函数当布尔值用": "function g(x: int): int;\n"
                                        "procedure f() returns (y: int) requires g(1); { y := 0; }",
            "函数体引用参数以外的变量": "var g: int;\nfunction f(x: int): int { x + g }\n"
                                      "procedure p() returns () { }",
            "递归定义": "function f(x: int): int { f(x) }\nprocedure p() returns () { }",
            "互递归定义": "function f(x: int): int { g(x) }\nfunction g(x: int): int { f(x) }\n"
                         "procedure p() returns () { }",
            "函数体类型不对": "function f(x: int): int { x > 0 }\nprocedure p() returns () { }",
            "函数体里用 old": "function f(x: int): int { old(x) }\nprocedure p() returns () { }",
            "公理里有自由变量": "function g(x: int): int;\naxiom g(0) == y;\nprocedure f() returns () { }",
            "函数声明在使用之后": "procedure f() returns (r: int) ensures r == g(1); { r := 0; }\n"
                                "function g(x: int): int;",
            "函数名与全局变量重名": "var g: int;\nfunction g(x: int): int;\nprocedure f() returns () { }",
            "函数名重复": "function g(x: int): int;\nfunction g(y: int): int;\nprocedure f() returns () { }",
            "过程名与函数重名": "function g(x: int): int;\nprocedure g() returns () { }",
        }
        for name, src in cases.items():
            with self.subTest(name), self.assertRaises(ParseError):
                verify_source(src)

    def test_function_definition(self):
        """函数定义 function f(x: int): T { e }：按宏展开，没有量词；bool 定义可以直接当条件。"""
        src = ("function pos(x: int): bool { x > 0 }\n"
               "function same(x: int, y: int): bool { x == y }\n"
               "function double(x: int): int { x + x }\n"
               "procedure f(n: int) returns (y: int)\n"
               "  requires n > 0 && pos(n);\n"
               "  ensures pos(y) && !pos(-y) && same(y, double(n) + 1) && (pos(y) == pos(n));\n"
               "{ var i: int; i := 0; y := 1;\n"
               "  while (i < double(n))\n"
               "    invariant n > 0 && pos(n) && 0 <= i && i <= double(n) && pos(y) && same(y, i + 1);\n"
               "    decreases double(n) - i;\n"
               "  { y := y + 1; i := i + 1; } }")
        self.assertEqual(verify_source(src).status, "PASS")
        # 具体执行按定义求值
        outcome = run_text(src, {"n": 2})
        self.assertEqual(outcome.env["y"], 5)
        self.assertEqual(outcome.failures, [])

    def test_uninterpreted_bool_function(self):
        """没有函数体的 bool 函数：含义由公理给出，公理是每条 VC 的前提。"""
        src = ("function p(x: int): bool;\n"
               "function q(x: int): bool;\n"
               "axiom p(0);\n"
               "axiom !q(1);\n"
               "procedure f(n: int) returns (y: int)\n"
               "  requires true;\n"
               "  ensures p(0) && !q(1) && p(n) == p(n) && !(q(1) && p(0));\n"
               "{ y := 0; }")
        self.assertEqual(verify_source(src).status, "PASS")
        self.assertEqual(verify_source(src.replace("axiom !q(1);\n", "")).status, "FAIL")

    def test_spec_hash_covers_functions_and_axioms(self):
        from boogiefv.boogie_parser import parse_boogie
        from boogiefv.speclock import boogie_spec_hash
        base = self.loop()
        self.assertEqual(boogie_spec_hash(parse_boogie(base)),
                         boogie_spec_hash(parse_boogie(self.loop("s := s + a[i];  assert i >= 0;"))))
        changed = base.replace("m[hi - 1]", "m[hi - 1] + 1")
        self.assertNotEqual(boogie_spec_hash(parse_boogie(base)),
                            boogie_spec_hash(parse_boogie(changed)))


class TestTermination(unittest.TestCase):
    """decreases：写了才证明终止，不写只证部分正确性。"""

    COUNT = ("procedure f(n: int) returns (y: int)\n"
             "  requires n >= 0;\n"
             "  ensures y == n;\n"
             "{ var i: int; i := 0; y := 0;\n"
             "  while (i < n)\n"
             "    invariant y == i;\n"
             "    invariant i <= n;\n"
             "    @D@\n"
             "  { y := y + 1; i := i + 1; } }")

    def source(self, decreases):
        return self.COUNT.replace("@D@", decreases)

    def kinds(self, src):
        return [r.vc.kind for r in verify_source(src).results]

    def invalid(self, src):
        return [r for r in verify_source(src).results if r.status == "invalid"]

    def test_terminating_loop_passes_with_variant(self):
        src = self.source("decreases n - i;")
        self.assertEqual(verify_source(src).status, "PASS")
        self.assertEqual(self.kinds(src), ["entry", "preserve", "exit", "variant", "variant"])

    def test_loop_without_variant_is_only_partially_correct(self):
        src = self.source("")
        self.assertEqual(verify_source(src).status, "PASS")
        self.assertNotIn("variant", self.kinds(src))

    def test_variant_that_does_not_decrease_is_rejected(self):
        failed = self.invalid(self.source("decreases 1;"))
        self.assertEqual([r.vc.kind for r in failed], ["variant"])
        self.assertIn("严格下降", failed[0].vc.description)
        self.assertEqual(failed[0].vc.line, 5)     # while 那一行

    def test_variant_that_can_go_negative_is_rejected(self):
        # i 每次加 2，n 为奇数时越过 n 继续跑：n - i 每轮都减，但会减成负数
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires n >= 0;\n"
               "  ensures true;\n"
               "{ var i: int; i := 0;\n"
               "  while (i != n)\n"
               "    invariant i >= 0;\n"
               "    decreases n - i;\n"
               "  { i := i + 2; } }")
        failed = self.invalid(src)
        self.assertEqual([r.vc.kind for r in failed], ["variant"])
        self.assertIn("非负", failed[0].vc.description)

    def test_growing_loop_is_rejected_only_with_variant(self):
        grow = ("procedure f(n: int) returns (y: int)\n"
                "  requires n >= 0;\n"
                "  ensures true;\n"
                "{ y := n;\n"
                "  while (y >= 0)\n"
                "    invariant y >= 0;\n"
                "    @D@\n"
                "  { y := y + 1; } }")
        self.assertEqual(verify_source(grow.replace("@D@", "")).status, "PASS")
        failed = self.invalid(grow.replace("@D@", "decreases y;"))
        self.assertEqual([r.vc.kind for r in failed], ["variant"])

    def test_variant_must_be_int(self):
        src = ("procedure f(b: bool) returns (y: int)\n"
               "  ensures true;\n"
               "{ y := 0;\n"
               "  while (b)\n"
               "    invariant true;\n"
               "    decreases b;\n"
               "  { y := y + 1; } }")
        with self.assertRaises(ParseError):
            verify_source(src)

    def test_inner_loop_exit_is_used_for_the_outer_variant(self):
        """外层循环的下降条件经过内层循环：要靠"内层循环退出时 j == 2"这条 VC 才证得出来。"""
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires n >= 0;\n"
               "  ensures y == 0;\n"
               "{ var i: int; var j: int; i := n; y := 0;\n"
               "  while (i > 0)\n"
               "    invariant i >= 0;\n"
               "    invariant y == 0;\n"
               "    decreases i;\n"
               "  { j := 0;\n"
               "    while (j < 2)\n"
               "      invariant j >= 0;\n"
               "      invariant j <= 2;\n"
               "    { j := j + 1; }\n"
               "    i := i - j + 1; } }")
        self.assertEqual(verify_source(src).status, "PASS")
        kinds = self.kinds(src)
        # 内层循环的保持 VC 与后条件无关，只收一条；它的退出 VC 在"保持"和"下降"两个
        # 后条件下各有一条（都带着外层循环的不变式与条件作前提）
        self.assertEqual((kinds.count("preserve"), kinds.count("exit"), kinds.count("variant")),
                         (2, 3, 2))


class TestRecursion(unittest.TestCase):
    """递归过程：必须写 decreases，递归调用处度量严格下降。"""

    COUNT = ("procedure count(n: int) returns (r: int)\n"
             "  requires 0 <= n;\n"
             "  ensures r == 0;\n"
             "  @D@\n"
             "{ var t: int;\n"
             "  if (n == 0) { r := 0; } else { call t := count(n - 1); r := t; } }")

    EVEN_ODD = ("procedure is_even(n: int) returns (r: int)\n"
                "  requires 0 <= n;\n"
                "  ensures r == 1 || r == 0;\n"
                "  decreases n;\n"
                "{ var t: int;\n"
                "  if (n == 0) { r := 1; } else { call t := is_odd(n - 1); r := t; } }\n"
                "procedure is_odd(n: int) returns (r: int)\n"
                "  requires 0 <= n;\n"
                "  ensures r == 1 || r == 0;\n"
                "  decreases n;\n"
                "{ var t: int;\n"
                "  if (n == 0) { r := 0; } else { call t := is_even(n - 1); r := t; } }")

    def test_recursive_procedure_with_decreases_passes(self):
        report = verify_source(self.COUNT.replace("@D@", "decreases n;"))
        self.assertEqual(report.status, "PASS")
        self.assertEqual([r.vc.kind for r in report.results], ["entry", "decreases"])
        self.assertIn("严格下降", report.results[1].vc.description)

    def test_measure_that_does_not_decrease_is_rejected(self):
        report = verify_source(self.COUNT.replace("@D@", "decreases 1;"))
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual([r.vc.kind for r in failed], ["decreases"])

    def test_recursion_without_decreases_is_rejected(self):
        with self.assertRaises(ParseError) as caught:
            verify_source(self.COUNT.replace("@D@", ""))
        self.assertIn("必须写 decreases", str(caught.exception))

    def test_decreases_must_be_an_int_expression_over_the_parameters(self):
        for bad in ("decreases n + 1.0;", "decreases r;"):
            with self.subTest(bad), self.assertRaises(ParseError):
                verify_source(self.COUNT.replace("@D@", bad))

    def test_mutual_recursion(self):
        self.assertEqual(verify_source(self.EVEN_ODD).status, "PASS")
        report = verify_source(self.EVEN_ODD.replace("call t := is_even(n - 1)", "call t := is_even(n)"))
        self.assertEqual(report.status, "FAIL")
        self.assertEqual([r.vc.kind for r in report.results if r.status == "invalid"], ["decreases"])

    def test_recursion_runs_in_the_interpreter(self):
        outcome = run_text(self.COUNT.replace("@D@", "decreases n;"), {"n": 5})
        self.assertEqual(outcome.failures, [])
        self.assertEqual(outcome.env["r"], 0)


class TestVacuity(unittest.TestCase):
    """规约空洞：前条件或循环不变式不可满足时，VC 的前提恒假，后条件是"证过"的。"""

    def warnings(self, src):
        return [w["description"] for w in verify_source(src).warnings]

    def test_contradictory_precondition(self):
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires n > 0 && n < 0;\n"
               "  ensures y == 12345;\n"
               "{ y := 0; }")
        report = verify_source(src)
        self.assertEqual(report.status, "PASS")          # 后条件是假的，却"证过"了
        self.assertEqual(len(report.warnings), 1)
        self.assertIn("前条件自相矛盾", report.warnings[0]["description"])
        self.assertIn("规约空洞", format_report(report))
        self.assertEqual(report.to_dict()["warnings"], report.warnings)

    def test_loop_that_never_exits(self):
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires true;\n"
               "  ensures y == 12345;\n"
               "{ var i: int; i := 0; y := 0;\n"
               "  while (i >= 0)\n"
               "    invariant i >= 0;\n"
               "  { } }")
        report = verify_source(src)
        self.assertEqual(report.status, "PASS")
        self.assertTrue(any("循环不会退出" in d for d in self.warnings(src)))
        self.assertEqual(report.warnings[0]["line"], 5)

    def test_unreachable_loop(self):
        """n >= 0 的过程里，if (n < 0) 分支里的循环不可达：只报最粗的一级。"""
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires n >= 0;\n"
               "  ensures y == 0;\n"
               "{ var i: int; i := 0; y := 0;\n"
               "  if (n < 0) {\n"
               "    while (i < n)\n"
               "      invariant i >= 0;\n"
               "    { i := i + 1; }\n"
               "  } }")
        found = self.warnings(src)
        self.assertEqual(len(found), 1)
        self.assertIn("循环不可达", found[0])

    def test_contradictory_invariant(self):
        """不变式自相矛盾：可达的循环在入口 VC 上就被拒收；不可达的循环里它让一切后条件变空。"""
        loop = ("  while (i < n)\n"
                "    invariant i >= 0 && i < 0;\n"
                "  { i := i + 1; }\n")
        head = ("procedure f(n: int) returns (y: int)\n"
                "  requires n >= 0;\n"
                "  ensures y == 0;\n"
                "{ var i: int; i := 0; y := 0;\n")
        self.assertEqual(verify_source(head + loop + "}").status, "FAIL")
        found = self.warnings(head + "  if (n < 0) {\n" + loop + "  } }")
        self.assertEqual(len(found), 1)
        self.assertIn("不变式自相矛盾", found[0])

    def test_loop_body_never_runs(self):
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires true;\n"
               "  ensures y == 0;\n"
               "{ var i: int; i := 0; y := 0;\n"
               "  while (i < 0)\n"
               "    invariant i == 0;\n"
               "  { i := i + 1; } }")
        found = self.warnings(src)
        self.assertTrue(any("循环体不可达" in d for d in found))
        self.assertFalse(any("循环不会退出" in d for d in found))

    def test_ordinary_program_has_no_warnings(self):
        src = ("procedure f(n: int) returns (y: int)\n"
               "  requires n >= 0;\n"
               "  ensures y == n;\n"
               "{ var i: int; i := 0; y := 0;\n"
               "  while (i < n)\n"
               "    invariant i >= 0 && i <= n && y == i;\n"
               "  { i := i + 1; y := y + 1; } }")
        report = verify_source(src)
        self.assertEqual(report.status, "PASS")
        self.assertEqual(report.warnings, [])
        self.assertEqual(report.to_dict()["warnings"], [])
        self.assertNotIn("规约空洞", format_report(report))


class TestHavoc(unittest.TestCase):
    """havoc x：x 之后取任意值。引入的新名字不能和程序里已声明的变量撞名。"""

    CAPTURE = ("procedure h() returns (y: int)\n"
               "  requires true;\n"
               "  ensures y == 5;\n"
               "{ var x: int;\n"
               "  var x__havoc: int;\n"
               "  x__havoc := 5;\n"
               "  havoc x;\n"
               "  y := x; }")

    def test_fresh_name_does_not_collide_with_a_declared_variable(self):
        """程序里有个变量恰好叫 x__havoc：它不是 havoc 出来的值，后条件 y == 5 不成立。"""
        self.assertEqual(verify_source(self.CAPTURE).status, "FAIL")
        self.assertEqual(verify_source(self.CAPTURE.replace("x__havoc", "x_h")).status, "FAIL")

    def test_havoc_is_unconstrained(self):
        """没有撞名时：havoc 之后 x 可以是任何值，只有对所有值都成立的后条件才通过。"""
        text = ("procedure h() returns (y: int)\n"
                "  requires true;\n"
                "  ensures y == y;\n"
                "{ var x: int;\n"
                "  havoc x;\n"
                "  y := x; }")
        self.assertEqual(verify_source(text).status, "PASS")
        self.assertEqual(verify_source(text.replace("y == y", "y >= 0")).status, "FAIL")


class TestLoopContext(unittest.TestCase):
    """循环 VC 的前提是"到达这个循环时"成立的事实：分支条件、外层循环的不变式在赋值、
    havoc、调用之后可能不再成立，不能再拿来当循环 VC 的前提（否则错误的程序会被证过）。"""

    def check(self, src, expect):
        report = verify_source(src, 5000)
        self.assertEqual(report.status, expect, [(r.status, r.vc.description) for r in report.results])
        return report

    def test_stale_branch_condition_is_not_reused(self):
        # x == 0 时：x := 1，i := 5，循环把 k 加到 10。退出时 i == 5，ensures i == 0 不成立
        self.check("""
procedure p(x: int, i: int, k: int)
  requires i == 0 && k == 0;
  ensures i == 0;
{
  if (x == 0) {
    x := 1;
    i := 5;
    while (k < 10)
      invariant k <= 10 && (x == 1 || i == 0);
    { k := k + 1; }
  }
}
""", "FAIL")

    def test_stale_outer_invariant_is_not_reused(self):
        # 外层不变式 y == 0 在内层循环之前被 y := 1 破坏，之后又恢复
        self.check("""
procedure q(i: int, j: int, y: int)
  requires i == 0 && j == 0 && y == 0;
  ensures j == 0;
{
  while (i < 10)
    invariant i >= 0 && i <= 10 && y == 0 && j == 0;
  {
    y := 1;
    while (j < 10)
      invariant y == 0 || j == 0;
    { j := j + 1; }
    y := 0;
    i := i + 1;
  }
}
""", "FAIL")

    def test_stale_outer_condition_is_not_reused(self):
        self.check("""
procedure r(i: int, j: int)
  requires i == 0 && j == 0;
  ensures j == 0;
{
  while (i < 10)
    invariant i >= 0 && j == 0;
  {
    i := 20;
    while (j < 10)
      invariant i < 10 || j == 0;
    { j := j + 1; }
    i := i + 1;
  }
}
""", "FAIL")

    def test_havoc_drops_facts_about_the_variable(self):
        self.check("""
procedure h(x: int, k: int)
  requires k == 0;
  ensures k == 0;
{
  if (x == 0) {
    havoc x;
    while (k < 10)
      invariant x != 1 || k == 0;
    { k := k + 1; }
  }
}
""", "FAIL")

    def test_call_drops_facts_about_modified_globals(self):
        self.check("""
var g: int;
procedure setg() modifies g; ensures g == 1; { g := 1; }
procedure c(k: int)
  requires k == 0 && g == 0;
  ensures k == 0;
{
  if (g == 0) {
    call setg();
    while (k < 10)
      invariant g != 1 || k == 0;
    { k := k + 1; }
  }
}
""", "FAIL")

    def test_assume_before_loop_is_a_premise(self):
        self.check("""
procedure a(x: int, n: int)
  requires n >= 0;
  ensures x > 0;
{
  assume x > 0;
  var i: int;
  i := 0;
  while (i < n)
    invariant i <= n;
  { i := i + 1; }
}
""", "PASS")

    def test_assert_before_loop_is_a_premise(self):
        self.check("""
procedure f(x: int, n: int)
  requires n >= 0 && x > 0;
  ensures x > 0;
{
  assert x > 0;
  var i: int;
  i := 0;
  while (i < n)
    invariant i <= n;
  { i := i + 1; }
}
""", "PASS")

    def test_facts_about_the_old_value_are_kept_under_a_new_name(self):
        # 内层循环的退出 VC 要用 i <= n：它来自外层的 i < n 加上 i := i + 1
        self.check("""
procedure b(n: int)
  requires n >= 2;
  ensures true;
{
  var i: int; var j: int;
  i := 0;
  while (i < n)
    invariant 0 <= i && i < n;
  {
    i := i + 1;
    j := 0;
    while (j < 10)
      invariant 0 <= j && j <= 10 && i <= n;
    { j := j + 1; }
    i := i - 1;
  }
}
""", "PASS")

    def test_if_with_identical_branches_keeps_facts(self):
        self.check("""
procedure d(c: bool, x: int, k: int, n: int)
  requires k == 0 && x == 0 && n == 1;
  ensures true;
{
  while (k < n)
    invariant k <= n && x == 0;
  {
    if (c) { x := 0; } else { x := 0; }
    while (k < 10)
      invariant x == 0 || k == 0;
    { k := k + 1; }
    k := n;
  }
}
""", "PASS")

    def test_if_with_different_branches_drops_facts(self):
        self.check("""
procedure e(c: bool, x: int, k: int, n: int)
  requires k == 0 && x == 0 && n == 1;
  ensures true;
{
  while (k < n)
    invariant k <= n && x == 0;
  {
    if (c) { x := 1; } else { x := 0; }
    while (k < 10)
      invariant x == 0 || k == 0;
    { k := k + 1; }
    k := n;
  }
}
""", "FAIL")

    def test_exit_facts_of_an_earlier_loop_are_premises(self):
        self.check("""
procedure g(n: int)
  requires n >= 1;
  ensures true;
{
  var i: int; var j: int;
  i := 0;
  while (i < n)
    invariant i <= n;
  { i := i + 1; }
  j := 0;
  while (j < 10)
    invariant i >= n;
  { j := j + 1; }
}
""", "PASS")


class TestSolverIsolation(unittest.TestCase):
    def test_solving_a_vc_leaves_the_main_z3_context_untouched(self):
        """Z3 的求解时间随上下文里已有表达式的编号变化（tile_max 的退出 VC 在某些偏移下超过 10 秒），
        所以每条 VC 在独立的上下文里求解：解完之后主上下文里不多出表达式，结论不受之前解过什么影响。"""
        import z3

        from boogiefv.boogie_parser import parse_boogie
        from boogiefv.solver import solve_vc
        from boogiefv.vcgen import generate_vcs

        vc = generate_vcs(parse_boogie(
            "procedure f(x: int) returns (y: int)\n"
            "  requires x >= 0;\n"
            "  ensures y >= 0;\n"
            "{ y := x + 1; }"))[0]
        before = z3.Int("__probe_before").get_id()
        self.assertEqual(solve_vc(vc, 10000).status, "valid")
        after = z3.Int("__probe_after").get_id()
        self.assertLessEqual(after - before, 1)


if __name__ == "__main__":
    unittest.main()
