"""命令行：--json 时标准输出只有一个 JSON 对象，退出码与结论一致。"""
import contextlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from boogiefv.__main__ import main

ROOT = pathlib.Path(__file__).resolve().parent.parent
TRITON = ROOT / "examples" / "triton"


def run(argv):
    """跑一次命令行，返回 (退出码, 标准输出)。"""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class TestJsonProtocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def copy(self, name):
        return self.write(name, (TRITON / name).read_text(encoding="utf-8"))

    def test_pass(self):
        code, out = run(["--json", "--triton", self.copy("vector_add.py")])
        self.assertEqual(code, 0)
        data = json.loads(out)          # 整个输出就是一个 JSON 对象
        self.assertEqual(data["status"], "PASS")
        self.assertIsInstance(data["notes"], list)
        self.assertTrue(data["results"])
        self.assertTrue(all(r["status"] == "valid" for r in data["results"]))

    def test_fail_carries_a_counterexample(self):
        code, out = run(["--json", "--triton", self.copy("vector_add_bug.py")])
        self.assertEqual(code, 1)
        data = json.loads(out)
        self.assertEqual(data["status"], "FAIL")
        invalid = [r for r in data["results"] if r["status"] == "invalid"]
        self.assertTrue(invalid)
        self.assertTrue(any(r["counterexample"] for r in invalid))

    def test_frontend_rejection_is_a_parse_error(self):
        path = self.write("k.py", "import triton\nimport triton.language as tl\n\n"
                                 "@triton.jit\ndef k(x_ptr, BLOCK: tl.constexpr):\n"
                                 "    \"\"\"triton-fv\n    const: BLOCK = 4\n    size: x_ptr = 4\n\"\"\"\n"
                                 "    x = tl.load(x_ptr + tl.arange(0, BLOCK))\n"
                                 "    tl.store(x_ptr + tl.arange(0, BLOCK), tl.histogram(x))\n")
        code, out = run(["--json", "--triton", path])
        self.assertEqual(code, 2)
        data = json.loads(out)
        self.assertEqual((data["status"], data["kind"]), ("ERROR", "parse"))
        self.assertIn("tl.histogram", data["error"])

    def test_syntax_error_is_a_parse_error(self):
        code, out = run(["--json", "--triton", self.write("bad.py", "def f(:\n")])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["kind"], "parse")

    def test_broken_spec_lock(self):
        path = self.copy("vector_add.py")
        code, out = run(["--json", "lock", "--triton", path])
        self.assertEqual(code, 0)
        locked = json.loads(out)
        self.assertEqual(locked["status"], "LOCKED")
        self.assertTrue(pathlib.Path(locked["lock_file"]).exists())
        text = pathlib.Path(path).read_text(encoding="utf-8")
        pathlib.Path(path).write_text(
            text.replace("read(x_ptr, offsets) + read(y_ptr, offsets)",
                         "read(x_ptr, offsets) - read(y_ptr, offsets)"), encoding="utf-8")
        code, out = run(["--json", "--triton", path])
        self.assertEqual(code, 3)
        data = json.loads(out)
        self.assertEqual((data["status"], data["kind"]), ("ERROR", "spec_lock"))

    def test_expect_checks_the_given_hash_without_the_lock_file(self):
        # --expect：调用方自己记着"锁住的是哪个版本"，验证器不去读旁边的锁文件
        path = self.copy("vector_add.py")
        code, out = run(["--json", "--triton", path])
        spec = json.loads(out)["spec_version"]
        code, out = run(["--json", "--triton", "--expect", spec, path])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["spec_matches_lock"])
        code, out = run(["--json", "--triton", "--expect", "sha256:0", path])
        self.assertEqual(code, 3)
        self.assertEqual(json.loads(out)["kind"], "spec_lock")

    def test_usage_and_io_errors(self):
        code, out = run(["--json"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["kind"], "usage")
        code, out = run(["--json", "--triton", str(self.dir / "missing.py")])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out)["kind"], "io")

    def test_internal_error_is_not_a_pass(self):
        with mock.patch("boogiefv.__main__.verify_triton", side_effect=RuntimeError("boom")):
            code, out = run(["--json", "--triton", self.copy("vector_add.py")])
        self.assertEqual(code, 2)
        data = json.loads(out)
        self.assertEqual((data["status"], data["kind"]), ("ERROR", "internal"))
        self.assertIn("boom", data["error"])

    def test_text_mode_prints_the_report(self):
        code, out = run(["--triton", self.copy("vector_add.py")])
        self.assertEqual(code, 0)
        self.assertIn("结论: PASS", out)
        self.assertIn("备注: ", out)


if __name__ == "__main__":
    unittest.main()
