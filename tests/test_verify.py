import pathlib
import unittest

from boogiefv import verify_source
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


if __name__ == "__main__":
    unittest.main()
