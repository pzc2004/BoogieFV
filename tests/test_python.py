import pathlib
import unittest

from boogiefv.pyfront import PythonError, verify_python
from boogiefv.speclock import SpecLockError

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples" / "python"


def source(name):
    return (EXAMPLES / name).read_text(encoding="utf-8")


def fn(body, doc=(), params="x: int", ret="int", name="f"):
    """拼一个带 docstring 规约的函数源码。"""
    out = [f"def {name}({params}) -> {ret}:"]
    if doc:
        out.append('    """')
        out += [f"    {line}" for line in doc]
        out.append('    """')
    out += ["    " + line if line.strip() else "" for line in body.splitlines()]
    return "\n".join(out) + "\n"


def verify(text):
    return verify_python(text)[0]


def failed(report):
    return [r for r in report.results if r.status == "invalid"]


class TestPythonExamples(unittest.TestCase):
    def test_examples_pass(self):
        for name in ("abs_value", "clamp", "count_even", "fib", "grow_forever", "is_even",
                     "is_sorted", "max_list", "sum_list", "sum_to"):
            with self.subTest(name):
                self.assertEqual(verify(source(f"{name}.py")).status, "PASS")

    def test_wrong_accumulation_fails(self):
        report = verify(source("sum_to_bug.py"))
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(failed(report)[0].vc.kind, "preserve")   # 不变式保持不住
        self.assertEqual(failed(report)[0].vc.line, 9)            # while 那一行

    def test_index_out_of_range_is_located(self):
        report = verify(source("index_oob.py"))
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(len(failed(report)), 1)
        self.assertEqual(failed(report)[0].vc.kind, "assert")
        self.assertIn("列表下标越界", failed(report)[0].vc.description)
        self.assertEqual(failed(report)[0].vc.line, 6)


class TestPythonFeatures(unittest.TestCase):
    def test_bool_result(self):
        self.assertEqual(verify(source("is_even.py")).status, "PASS")
        wrong = source("is_even.py").replace("    return n % 2 == 0", "    return n % 2 == 1")
        self.assertEqual(verify(wrong).status, "FAIL")

    def test_assert_statement(self):
        good = fn("assert x >= 0\nreturn x", ["requires: x >= 0", "ensures: result >= 0"])
        self.assertEqual(verify(good).status, "PASS")
        bad = fn("assert x > 0\nreturn x", ["requires: x >= 0", "ensures: result >= 0"])
        report = verify(bad)
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(failed(report)[0].vc.kind, "assert")
        self.assertIn("assert 不成立", failed(report)[0].vc.description)
        self.assertEqual(failed(report)[0].vc.line, 6)   # assert x > 0 那一行

    def test_min_max_abs(self):
        self.assertEqual(verify(fn("return max(abs(x), 0)", ["ensures: result >= 0"])).status, "PASS")
        self.assertEqual(verify(fn("return min(x, 3)", ["ensures: result <= 3"])).status, "PASS")
        self.assertEqual(verify(fn("return abs(x)", ["ensures: result > 0"])).status, "FAIL")

    def test_min_max_abs_in_specs(self):
        good = fn("return abs(x)", ["requires: x >= -5 and x <= 5",
                                    "ensures: result == abs(x) and result <= 5"])
        self.assertEqual(verify(good).status, "PASS")
        bad = fn("return abs(x)", ["requires: x >= -5 and x <= 5", "ensures: result == -abs(x)"])
        self.assertEqual(verify(bad).status, "FAIL")

    def test_chained_and_tuple_assignment(self):
        """a = b = e 与 a, b = b, a：先求值右边，再从左到右赋值。"""
        good = fn("a = b = x\nc, d = b, a\nreturn c - d", ["ensures: result == 0"])
        self.assertEqual(verify(good).status, "PASS")
        bad = fn("a, b = x, x + 1\nreturn a - b", ["ensures: result == 0"])
        self.assertEqual(verify(bad).status, "FAIL")

    def test_overflow_check(self):
        body = "return x * 2"
        report = verify(fn(body, ["overflow: int32", "ensures: result >= 0"]))
        self.assertEqual(report.status, "FAIL")
        self.assertEqual(failed(report)[0].vc.kind, "overflow")
        self.assertEqual(failed(report)[0].vc.line, 6)   # return x * 2 那一行
        bounded = fn(body, ["overflow: int32", "requires: x >= 0 and x <= 1000",
                            "ensures: result >= 0"])
        self.assertEqual(verify(bounded).status, "PASS")

    def test_old(self):
        good = fn("x = x + 1\nreturn x", ["ensures: result == old(x) + 1"])
        self.assertEqual(verify(good).status, "PASS")
        bad = fn("x = x + 1\nreturn x + 1", ["ensures: result == old(x) + 1"])
        self.assertEqual(verify(bad).status, "FAIL")

    def test_list_update_and_old(self):
        text = fn("a[0] = v\nreturn a[0]",
                  ["requires: len(a) >= 2", "ensures: a[0] == v and a[1] == old(a[1])",
                   "ensures: result == v"], params="a: list[int], v: int")
        self.assertEqual(verify(text).status, "PASS")

    def test_append_changes_length(self):
        text = fn("a.append(v)\nreturn v",
                  ["ensures: len(a) == old(len(a)) + 1", "ensures: a[old(len(a))] == v"],
                  params="a: list[int], v: int")
        self.assertEqual(verify(text).status, "PASS")

    def test_list_literal_and_len(self):
        text = fn("a = [x, x + 1]\nreturn a[1] + len(a)",
                  ["ensures: result == x + 3"])
        self.assertEqual(verify(text).status, "PASS")

    def test_for_with_step(self):
        text = fn("s = 0\nfor i in range(0, n, 2):\n    s = s + i\nreturn s",
                  ["requires: n >= 0", "ensures: result >= 0", "invariant: s >= 0"],
                  params="n: int")
        self.assertEqual(verify(text).status, "PASS")

    def test_calls(self):
        self.assertEqual(verify(source("clamp.py")).status, "PASS")
        text = ("def helper(x: int) -> int:\n"
                '    """ensures: result == x + 1"""\n'
                "    return x + 1\n"
                "\n"
                "def main(x: int) -> int:\n"
                '    """ensures: result >= 0"""\n'
                "    if helper(x) > 0:\n"
                "        return helper(x)\n"
                "    else:\n"
                "        return 0\n")
        self.assertEqual(verify(text).status, "PASS")

    def test_call_with_wrong_argument_is_caught(self):
        text = ("def helper(a: list[int]) -> int:\n"
                '    """ensures: result == len(a)"""\n'
                "    return len(a)\n"
                "\n"
                "def main(x: int) -> int:\n"
                '    """ensures: result >= 0"""\n'
                "    return helper(x)\n")
        with self.assertRaises(PythonError):
            verify(text)

    def test_missing_loop_invariant_is_reported(self):
        text = fn("s = 0\ni = 0\nwhile i < n:\n    s = s + i\n    i = i + 1\nreturn s",
                  ["requires: n >= 0", "ensures: 2 * result == n * (n - 1)"], params="n: int")
        report = verify(text)
        self.assertEqual(report.status, "FAIL")
        # 自动补的不变式只有 n >= 0，循环体保持得住；退出时推不出后条件
        self.assertEqual({r.vc.kind for r in failed(report)}, {"exit"})


class TestPythonTermination(unittest.TestCase):
    DOC = ["requires: x >= 0", "ensures: result == 0", "invariant: x >= 0", "decreases: x"]

    def test_while_with_decreases_is_proved_to_terminate(self):
        report = verify(fn("while x > 0:\n    x = x - 1\nreturn x", self.DOC))
        self.assertEqual(report.status, "PASS")
        self.assertEqual([r.vc.kind for r in report.results],
                         ["entry", "preserve", "exit", "variant", "variant"])

    def test_non_terminating_while_is_rejected(self):
        report = verify(fn("while x > 0:\n    x = x + 1\nreturn x", self.DOC))
        self.assertEqual(report.status, "FAIL")
        self.assertEqual([r.vc.kind for r in failed(report)], ["variant"])
        self.assertIn("严格下降", failed(report)[0].vc.description)
        self.assertEqual(failed(report)[0].vc.line, 8)    # while 那一行

    def test_without_decreases_only_partial_correctness(self):
        report = verify(fn("while x > 0:\n    x = x + 1\nreturn x", self.DOC[:3]))
        self.assertEqual(report.status, "PASS")
        self.assertNotIn("variant", [r.vc.kind for r in report.results])

    def test_variant_must_strictly_decrease(self):
        text = fn("while x > 0:\n    x = x - 1\nreturn x", self.DOC[:3] + ["decreases: 1"])
        self.assertEqual([r.vc.kind for r in failed(verify(text))], ["variant"])

    def test_for_loops_terminate_automatically(self):
        text = fn("s = 0\nfor i in range(n):\n    s = s + 1\nreturn s",
                  ["requires: n >= 0", "ensures: result == n", "invariant: s == i"], params="n: int")
        report = verify(text)
        self.assertEqual(report.status, "PASS")
        self.assertEqual([r.vc.kind for r in report.results].count("variant"), 2)

    def test_wrong_variant_on_a_for_loop_is_rejected(self):
        text = fn("s = 0\nfor i in range(n):\n    s = s + 1\nreturn s",
                  ["requires: n >= 0", "ensures: result == n", "invariant: s == i",
                   "decreases i: n"], params="n: int")
        self.assertEqual([r.vc.kind for r in failed(verify(text))], ["variant"])


class TestPythonVacuity(unittest.TestCase):
    def test_non_terminating_loop_is_flagged(self):
        """grow_forever：不写 decreases 时验证通过，但循环不会退出，后条件是空的。"""
        report = verify(source("grow_forever.py"))
        self.assertEqual(report.status, "PASS")
        self.assertTrue(any("循环不会退出" in w["description"] for w in report.warnings))

    def test_terminating_loop_has_no_warning(self):
        self.assertEqual(verify(source("sum_to.py")).warnings, [])


class TestPythonRejects(unittest.TestCase):
    def test_unsupported_syntax(self):
        cases = {
            "浮点字面量": fn("return 1.5"),
            "真除法": fn("return x / 2"),
            "幂": fn("return x ** 2"),
            "字符串": fn('return "a"'),
            "None 当返回值": fn("return None"),
            "布尔参与算术": fn("return flag + 1", params="flag: bool"),
            "整数当条件": fn("if x:\n    return 1\nelse:\n    return 0"),
            "变量做除数": fn("return x // y", params="x: int, y: int"),
            "除数是 0": fn("return x // 0"),
            "链式比较": fn("return 0 < x < 10", ret="bool"),
            "in 运算符": fn("return x in a", params="x: int, a: list[int]", ret="bool"),
            "is 运算符": fn("return x is None", ret="bool"),
            "lambda": fn("return (lambda y: y)(x)"),
            "切片": fn("return a[0:2]", params="a: list[int]"),
            "列表相等": fn("return a == b", params="a: list[int], b: list[int]", ret="bool"),
            "列表别名": fn("b = a\nreturn len(b)", params="a: list[int]"),
            "列表参与算术": fn("return a + 1", params="a: list[int]"),
            "下标在非列表上": fn("return x[0]"),
            "元组赋值个数不等": fn("a, b = 1, 2, 3\nreturn a"),
            "中途 return": fn("if x > 0:\n    return 1\nreturn 0"),
            "if 结尾只有一个分支 return": fn("if x > 0:\n    return 1\nelse:\n    return 0\nreturn x"),
            "break": fn("while x > 0:\n    break\nreturn x"),
            "continue": fn("while x > 0:\n    continue\nreturn x"),
            "for 遍历列表": fn("for v in a:\n    pass\nreturn x", params="x: int, a: list[int]"),
            "range 步长 0": fn("for i in range(0, 3, 0):\n    pass\nreturn x"),
            "range 步长是变量": fn("for i in range(0, 3, x):\n    pass\nreturn x"),
            "print": fn("print(x)\nreturn x"),
            "try": fn("try:\n    return x\nexcept ValueError:\n    return 0"),
            "raise": fn("raise ValueError"),
            "with": fn("with open('f') as g:\n    pass\nreturn x"),
            "global": fn("global y\nreturn x"),
            "del": fn("del x\nreturn 0"),
            "推导式": fn("a = [i for i in range(3)]\nreturn len(a)"),
            "嵌套函数": fn("def g(y: int) -> int:\n    return y\nreturn g(x)"),
            "参数没标注": "def f(x) -> int:\n    return x\n",
            "返回类型不支持": "def f(x: int) -> float:\n    return x\n",
            "列表元素类型不支持": "def f(a: list[str]) -> int:\n    return len(a)\n",
            "默认参数": "def f(x: int = 0) -> int:\n    return x\n",
            "*args": "def f(*xs: int) -> int:\n    return 0\n",
            "关键字参数调用": ("def g(y: int) -> int:\n"
                          '    """ensures: result == y"""\n'
                          "    return y\n"
                          "def f(x: int) -> int:\n"
                          "    return g(y=x)\n"),
            "装饰器": "import functools\n\n\n@functools.cache\ndef f(x: int) -> int:\n    return x\n",
            "未定义的函数": fn("return g(x)"),
            "被调用函数没写 ensures": ("def g(y: int) -> int:\n"
                                 "    return y\n"
                                 "def f(x: int) -> int:\n"
                                 "    return g(x)\n"),
            "递归": ("def f(x: int) -> int:\n"
                   '    """ensures: result >= 0"""\n'
                   "    return f(x)\n"),
            "模块级变量": "N = 10\n\n\n" + fn("return x"),
            "类": "class A:\n    pass\n\n\n" + fn("return x"),
            "模块级 while": "while True:\n    pass\n\n\n" + fn("return x"),
            "没有函数": "x = 1\n",
            "invariant 变量名不对": fn("for i in range(3):\n    pass\nreturn x",
                                     ["invariant k: i >= 0"]),
            "多个循环没写循环变量": fn("for i in range(3):\n    pass\n"
                                     "for j in range(3):\n    pass\nreturn x",
                                     ["invariant: i >= 0"]),
            "decreases 不是整数": fn("while x > 0:\n    x = x - 1\nreturn x",
                                  ["invariant: x >= 0", "decreases: x > 0"]),
            "decreases 变量名不对": fn("for i in range(3):\n    pass\nreturn x",
                                    ["decreases k: i"]),
            "多个循环没写循环变量 decreases": fn("for i in range(3):\n    pass\n"
                                            "for j in range(3):\n    pass\nreturn x",
                                            ["decreases: i"]),
            "两条 decreases": fn("while x > 0:\n    x = x - 1\nreturn x",
                              ["invariant: x >= 0", "decreases: x", "decreases: x - 1"]),
            "decreases 没有表达式": fn("return x", ["decreases:"]),
            "decreases 引用未定义变量": fn("while x > 0:\n    x = x - 1\nreturn x",
                                      ["invariant: x >= 0", "decreases: y"]),
            "没有循环却写了 decreases": fn("return x", ["decreases: x"]),
            "overflow 类型不对": fn("return x", ["overflow: f16"]),
            "规约表达式语法错": fn("return x", ["ensures: result == "]),
            "while 条件里调用函数": ("def g(y: int) -> int:\n"
                                '    """ensures: result == y"""\n'
                                "    return y\n"
                                "def f(x: int) -> int:\n"
                                '    """ensures: result >= 0"""\n'
                                "    while g(x) > 0:\n"
                                "        x = x + 1\n"
                                "    return x\n"),
            "规约里调用函数": ("def g(y: int) -> int:\n"
                          '    """ensures: result == y"""\n'
                          "    return y\n"
                          "def f(x: int) -> int:\n"
                          '    """ensures: result == g(x)"""\n'
                          "    return x\n"),
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(PythonError):
                verify(text)


class TestPythonLock(unittest.TestCase):
    def test_spec_hash_covers_docstring_only(self):
        base = fn("return x", ["ensures: result == x"])
        report, program = verify_python(base)
        same, _ = verify_python(fn("y = x\nreturn y", ["ensures: result == x"]))
        self.assertEqual(report.spec_version, same.spec_version)
        changed, _ = verify_python(fn("return x", ["ensures: result == x + 1"]))
        self.assertNotEqual(report.spec_version, changed.spec_version)
        with self.assertRaises(SpecLockError):
            verify_python(fn("return x", ["ensures: result == x + 1"]), lock=report.spec_version)
        self.assertEqual(verify_python(base, lock=report.spec_version)[0].status, "PASS")

    def test_invariant_is_not_part_of_the_spec(self):
        """循环不变式是证明提示：换一种写法不算改规约。"""
        body = "s = 0\ni = 0\nwhile i < n:\n    s = s + i\n    i = i + 1\nreturn s"
        doc = ["requires: n >= 0", "ensures: 2 * result == n * (n - 1)",
               "invariant: 0 <= i and i <= n", "invariant: 2 * s == i * (i - 1)"]
        base, _ = verify_python(fn(body, doc, params="n: int"))
        tuned, _ = verify_python(fn(body, doc[:2] + ["invariant: i >= 0 and i <= n"] + doc[3:],
                                    params="n: int"))
        self.assertEqual(base.status, "PASS")
        self.assertEqual(tuned.status, "PASS")
        self.assertEqual(base.spec_version, tuned.spec_version)

    def test_decreases_is_not_part_of_the_spec(self):
        """终止度量也是证明提示：补一条 decreases 不算改规约。"""
        body = "while x > 0:\n    x = x - 1\nreturn x"
        doc = ["requires: x >= 0", "ensures: result == 0", "invariant: x >= 0"]
        base, _ = verify_python(fn(body, doc))
        hinted, _ = verify_python(fn(body, doc + ["decreases: x"]))
        self.assertEqual(base.status, "PASS")
        self.assertEqual(hinted.status, "PASS")
        self.assertEqual(base.spec_version, hinted.spec_version)

    def test_signature_is_part_of_the_spec(self):
        """参数签名（名字、类型、返回类型）进规约 hash：改了直接拒收。"""
        base, _ = verify_python(fn("return x", ["ensures: result == x"]))
        for params, ret in (("x: bool", "bool"), ("x: int, y: int", "int")):
            with self.subTest(params=params):
                changed, _ = verify_python(fn("return x", ["ensures: result == x"],
                                               params=params, ret=ret))
                self.assertNotEqual(base.spec_version, changed.spec_version)
                with self.assertRaises(SpecLockError):
                    verify_python(fn("return x", ["ensures: result == x"],
                                     params=params, ret=ret), lock=base.spec_version)

    def test_notes_list_the_model_assumptions(self):
        _, program = verify_python(fn("return len(a)", params="a: list[int]"))
        self.assertTrue(any("a__len >= 0" in note for note in program.notes))
        self.assertTrue(any("按值传递" in note for note in program.notes))


if __name__ == "__main__":
    unittest.main()
