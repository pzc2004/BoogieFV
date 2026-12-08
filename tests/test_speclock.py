import pathlib
import tempfile
import unittest

from boogiefv import verify_source
from boogiefv.__main__ import main
from boogiefv.boogie_parser import parse_boogie
from boogiefv.speclock import (SpecLockError, boogie_spec_hash, read_lock,
                               triton_spec_hash, write_lock)
from boogiefv.triton_frontend import translate_triton, verify_triton

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples" / "triton"

SPEC = ("procedure f(n: int) returns (y: int)\n"
        "  requires n >= 0;\n"
        "  ensures y == 2 * n;\n")


def program(body):
    return parse_boogie(SPEC + body)


class TestBoogieSpecHash(unittest.TestCase):
    def test_implementation_does_not_change_hash(self):
        a = program("{ y := n + n; }")
        b = program("{ var i: int; i := 0; y := 0;\n"
                    "  while (i < n)\n"
                    "    invariant y == 2 * i;\n"
                    "    invariant i <= n;\n"
                    "  { y := y + 2; i := i + 1; } }")
        self.assertEqual(boogie_spec_hash(a), boogie_spec_hash(b))

    def test_reformatting_does_not_change_hash(self):
        a = program("{ y := n + n; }")
        b = parse_boogie("procedure f(n: int) returns (y: int)\n"
                         "  requires   n >= 0;\n"
                         "  ensures y == 2 * n;\n"
                         "{ y := n + n; }")
        self.assertEqual(boogie_spec_hash(a), boogie_spec_hash(b))

    def test_changing_ensures_changes_hash(self):
        a = boogie_spec_hash(program("{ y := n + n; }"))
        b = boogie_spec_hash(parse_boogie(
            SPEC.replace("y == 2 * n", "y == 3 * n") + "{ y := n + n; }"))
        self.assertNotEqual(a, b)

    def test_adding_assume_changes_hash(self):
        a = boogie_spec_hash(program("{ y := n + n; }"))
        b = boogie_spec_hash(program("{ assume n > 5; y := n + n; }"))
        self.assertNotEqual(a, b)

    def test_signature_changes_hash(self):
        a = boogie_spec_hash(parse_boogie(SPEC + "{ y := n + n; }"))
        b = boogie_spec_hash(parse_boogie(
            SPEC.replace("(n: int)", "(n: int, m: int)") + "{ y := n + n; }"))
        self.assertNotEqual(a, b)


class TestTritonSpecHash(unittest.TestCase):
    def source(self, name):
        return (EXAMPLES / f"{name}.py").read_text(encoding="utf-8")

    def test_body_does_not_change_hash(self):
        a = translate_triton(self.source("vector_add")).spec
        b = translate_triton(self.source("vector_add_bug")).spec
        self.assertEqual(triton_spec_hash(a), triton_spec_hash(b))

    def test_reformatting_spec_does_not_change_hash(self):
        a = triton_spec_hash(translate_triton(self.source("vector_add")).spec)
        text = self.source("vector_add").replace("assumes: n_elements >= 0",
                                                 "assumes:   n_elements   >=   0")
        b = triton_spec_hash(translate_triton(text).spec)
        self.assertEqual(a, b)

    def test_changing_spec_changes_hash(self):
        a = triton_spec_hash(translate_triton(self.source("vector_add")).spec)
        text = self.source("vector_add").replace(
            "read(x_ptr, offsets) + read(y_ptr, offsets)",
            "read(x_ptr, offsets) - read(y_ptr, offsets)")
        b = triton_spec_hash(translate_triton(text).spec)
        self.assertNotEqual(a, b)


class TestLockWorkflow(unittest.TestCase):
    def test_lock_then_verify_then_spec_change_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "f.bpl"
            path.write_text(SPEC + "{ y := n + n; }", encoding="utf-8")
            spec = boogie_spec_hash(parse_boogie(path.read_text(encoding="utf-8")))
            write_lock(path, spec)
            self.assertEqual(read_lock(path)["spec_version"], spec)

            # 改实现：规约没变，照常验证（结果是 FAIL，但不是因为规约）
            report = verify_source(SPEC + "{ y := n; }", lock=spec)
            self.assertEqual(report.status, "FAIL")
            self.assertTrue(report.spec_locked)
            self.assertTrue(report.spec_matches_lock)

            # 改规约：直接拒收
            changed = SPEC.replace("y == 2 * n", "y == n") + "{ y := n; }"
            with self.assertRaises(SpecLockError):
                verify_source(changed, lock=spec)

    def test_triton_lock_rejects_weakened_spec(self):
        text = (EXAMPLES / "vector_add.py").read_text(encoding="utf-8")
        spec = triton_spec_hash(translate_triton(text).spec)
        report, _ = verify_triton(text, lock=spec)
        self.assertEqual(report.status, "PASS")
        self.assertTrue(report.spec_locked)
        weakened = text.replace(
            "not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(y_ptr, offsets)",
            "True")
        with self.assertRaises(SpecLockError):
            verify_triton(weakened, lock=spec)

    def test_report_without_lock(self):
        data = verify_source(SPEC + "{ y := n + n; }").to_dict()
        self.assertFalse(data["spec_locked"])
        self.assertIsNone(data["spec_matches_lock"])
        self.assertTrue(data["source_version"].startswith("sha256:"))

    def test_cli_lock_verify_and_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "f.bpl"
            path.write_text(SPEC + "{ y := n + n; }", encoding="utf-8")
            self.assertEqual(main(["lock", str(path)]), 0)
            self.assertEqual(main([str(path)]), 0)
            path.write_text(SPEC.replace("y == 2 * n", "y == n") + "{ y := n; }",
                            encoding="utf-8")
            self.assertEqual(main([str(path)]), 3)


if __name__ == "__main__":
    unittest.main()
