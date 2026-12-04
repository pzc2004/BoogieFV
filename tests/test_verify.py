import pathlib
import unittest

from boogiefv import verify_source
from boogiefv.parser import ParseError

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"


def verify_example(name):
    return verify_source((EXAMPLES / name).read_text(encoding="utf-8"))


class TestExamples(unittest.TestCase):
    def test_abs_pass(self):
        self.assertEqual(verify_example("abs.imp").status, "PASS")

    def test_hw14_pass(self):
        # 符号执行有限展开只能 unknown 的程序，带不变式可证
        self.assertEqual(verify_example("hw14.imp").status, "PASS")

    def test_double_pass(self):
        self.assertEqual(verify_example("double.imp").status, "PASS")

    def test_offbyone_fail_with_reachable_counterexample(self):
        report = verify_example("offbyone.imp")
        self.assertEqual(report.status, "FAIL")
        failed = [r for r in report.results if r.status == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].vc.kind, "exit")
        ce = failed[0].counterexample
        self.assertGreaterEqual(ce["n"], 0)  # 反例满足前条件 n >= 0
        # 反例确实违反退出 VC：i = n+1 且 y = 2i，故 y = 2(n+1) != 2n
        self.assertEqual(ce["i"], ce["n"] + 1)
        self.assertEqual(ce["y"], 2 * ce["i"])
        self.assertNotEqual(ce["y"], 2 * ce["n"])

    def test_nonlinear_pass(self):
        # Z3 的 nlsat 能证明 x*x >= 0
        self.assertEqual(verify_example("nonlinear.imp").status, "PASS")


class TestLanguage(unittest.TestCase):
    def test_assert_violation(self):
        report = verify_source("pre x > 0;\nassert x < 0;\npost true;")
        self.assertEqual(report.status, "FAIL")
        ce = [r for r in report.results if r.status == "invalid"][0].counterexample
        self.assertGreater(ce["x"], 0)

    def test_nested_parens_backtracking(self):
        # (x + 1) * 2 > 0 中括号里是算术表达式，测试解析回退
        report = verify_source("pre (x + 1) * 2 > 0;\ny = x;\npost y >= -1;")
        self.assertEqual(report.status, "PASS")

    def test_boolean_parens(self):
        src = ("pre true;\n"
               "if ((x > 0) && (y > 0)) { z = 1; } else { z = 0; }\n"
               "post z >= 0;")
        self.assertEqual(verify_source(src).status, "PASS")

    def test_while_without_invariant_rejected(self):
        with self.assertRaises(ParseError):
            verify_source("pre x >= 0;\nwhile (x > 0) { x = x - 1; }\npost x == 0;")

    def test_skip(self):
        self.assertEqual(verify_source("pre x == 1;\nskip;\npost x == 1;").status,
                         "PASS")


def verify_boogie(name):
    return verify_example(f"boogie/{name}")


class TestBoogieSyntax(unittest.TestCase):

    def test_scale(self):
        self.assertEqual(verify_boogie("scale.bpl").status, "PASS")

    def test_double_with_multiple_invariants(self):
        self.assertEqual(verify_boogie("double.bpl").status, "PASS")

    def test_offbyone(self):
        report = verify_boogie("offbyone.bpl")
        self.assertEqual(report.status, "FAIL")
        ce = [r for r in report.results if r.status == "invalid"][0].counterexample
        self.assertEqual((ce["n"], ce["i"], ce["y"]), (0, 1, 2))

    def test_assume_and_havoc(self):
        self.assertEqual(verify_boogie("assume-havoc.bpl").status, "PASS")

    def test_implication(self):
        src = ("procedure imply(x: int) returns (y: int)\n"
               "  requires x > 0;\n"
               "  ensures y > 0 ==> y >= 0;\n"
               "{ y := x; }")
        self.assertEqual(verify_source(src).status, "PASS")


if __name__ == "__main__":
    unittest.main()
