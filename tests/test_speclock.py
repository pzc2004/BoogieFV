import pathlib
import tempfile
import unittest

from boogiefv import verify_source
from boogiefv.__main__ import main
from boogiefv.boogie_parser import parse_boogie
from boogiefv.speclock import (SpecLockError, boogie_spec_hash, read_lock,
                               triton_spec_hash, write_lock)
from boogiefv.triton import translate_triton, verify_triton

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

    def test_decreases_does_not_change_hash(self):
        body = "{ var i: int; i := 0;\n  while (i < n)\n    invariant i <= n;\n    @D@\n" \
               "  { i := i + 1; } }"
        a = program(body.replace("@D@", ""))
        b = program(body.replace("@D@", "decreases n - i;"))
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

    def hash_of(self, text):
        program = translate_triton(text)
        return triton_spec_hash(program.spec, program.signature)

    def test_body_does_not_change_hash(self):
        self.assertEqual(self.hash_of(self.source("vector_add")),
                         self.hash_of(self.source("vector_add_bug")))

    def test_reformatting_spec_does_not_change_hash(self):
        text = self.source("vector_add").replace("assumes: n_elements >= 0",
                                                 "assumes:   n_elements   >=   0")
        self.assertEqual(self.hash_of(self.source("vector_add")), self.hash_of(text))

    def test_changing_spec_changes_hash(self):
        text = self.source("vector_add").replace(
            "read(x_ptr, offsets) + read(y_ptr, offsets)",
            "read(x_ptr, offsets) - read(y_ptr, offsets)")
        self.assertNotEqual(self.hash_of(self.source("vector_add")), self.hash_of(text))

    def test_invariant_does_not_change_hash(self):
        """循环不变式是证明提示：agent 调整它不算改规约。"""
        text = self.source("loop_store").replace("invariant: 0 <= i and i <= 4",
                                                 "invariant: 0 <= i and i <= 5")
        self.assertNotEqual(text, self.source("loop_store"))
        self.assertEqual(self.hash_of(self.source("loop_store")), self.hash_of(text))

    def test_signature_changes_hash(self):
        """参数签名（名字、顺序、种类）进规约 hash。"""
        text = self.source("vector_add").replace(
            "def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):",
            "def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, extra, BLOCK_SIZE: tl.constexpr):")
        self.assertNotEqual(text, self.source("vector_add"))
        self.assertNotEqual(self.hash_of(self.source("vector_add")), self.hash_of(text))

    def test_lock_accepts_new_invariant_and_rejects_new_parameter(self):
        text = self.source("loop_store")
        spec = self.hash_of(text)
        tuned = text.replace("invariant: 0 <= i and i <= 4", "invariant: i <= 4 and 0 <= i")
        report, _ = verify_triton(tuned, lock=spec)
        self.assertEqual(report.status, "PASS")
        widened = text.replace("def window_sum_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):",
                               "def window_sum_kernel(x_ptr, out_ptr, n_elements, extra, BLOCK: tl.constexpr):")
        with self.assertRaises(SpecLockError):
            verify_triton(widened, lock=spec)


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
        program = translate_triton(text)
        spec = triton_spec_hash(program.spec, program.signature)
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
