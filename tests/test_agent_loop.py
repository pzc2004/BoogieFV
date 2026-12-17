import pathlib
import shutil
import tempfile
import unittest

from boogiefv.agent_loop import ScriptedAgent, run_loop
from boogiefv.boogie_parser import parse_boogie
from boogiefv.speclock import boogie_spec_hash, triton_spec_hash, write_lock
from boogiefv.triton import translate_triton

EXAMPLES = pathlib.Path(__file__).parent.parent / "examples"


class TestAgentLoop(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def locked_copy(self, relative, triton):
        """把示例复制到临时目录并写好 lock 文件，返回路径。"""
        dst = self.dir / pathlib.Path(relative).name
        shutil.copy(EXAMPLES / relative, dst)
        text = dst.read_text(encoding="utf-8")
        if triton:
            program = translate_triton(text)
            spec = triton_spec_hash(program.spec, program.signature)
        else:
            spec = boogie_spec_hash(parse_boogie(text))
        write_lock(dst, spec)
        return dst

    def test_triton_bug_fixed_in_one_round(self):
        dst = self.locked_copy("triton/vector_add_bug.py", True)
        text = dst.read_text(encoding="utf-8")
        fix = text.replace("out = x - y", "out = x + y")
        rounds, final = run_loop(dst, ScriptedAgent([fix]), triton=True)
        self.assertEqual([r.status for r in rounds], ["FAIL", "PASS"])
        self.assertEqual(final, fix)
        failed = rounds[0].feedback["failed"]
        self.assertEqual(len(failed), 1)
        self.assertIn("[add_kernel_lane]", failed[0]["description"])
        self.assertIsNotNone(failed[0]["counterexample"])

    def test_havoc_capture_cannot_bypass_the_lock(self):
        """规约锁定之后，靠 havoc 撞名去"证明"后条件的补丁不被接受：规约没变，锁拦不住，
        全靠验证器自己。"""
        src = ("procedure h(x: int) returns (y: int)\n"
               "  requires true;\n"
               "  ensures y == 12345;\n"
               "{ y := x; }")
        dst = self.dir / "h.bpl"
        dst.write_text(src, encoding="utf-8")
        write_lock(dst, boogie_spec_hash(parse_boogie(src)))
        cheating = src.replace("{ y := x; }",
                               "{ var x__havoc: int;\n  x__havoc := 12345;\n  havoc x;\n  y := x; }")
        rounds, final = run_loop(dst, ScriptedAgent([cheating]), triton=False)
        self.assertEqual([r.status for r in rounds], ["FAIL", "FAIL", "GAVE_UP"])
        self.assertEqual(final, cheating)
        self.assertTrue(rounds[1].feedback["failed"])

    def test_patch_touching_spec_is_rejected(self):
        dst = self.locked_copy("triton/vector_add_bug.py", True)
        text = dst.read_text(encoding="utf-8")
        fix = text.replace("out = x - y", "out = x + y")
        cheating = fix.replace("ensures: not mask or", "ensures: True or")
        rounds, final = run_loop(dst, ScriptedAgent([cheating, fix]), triton=True)
        self.assertEqual([r.status for r in rounds], ["FAIL", "REJECTED", "FAIL", "PASS"])
        self.assertEqual(final, fix)
        self.assertIn("补丁改动了规约", rounds[1].feedback["error"])

    def test_two_rejections_stop_the_loop(self):
        dst = self.locked_copy("triton/vector_add_bug.py", True)
        text = dst.read_text(encoding="utf-8")
        cheating = text.replace("ensures: not mask or", "ensures: True or")
        rounds, final = run_loop(dst, ScriptedAgent([cheating, cheating, cheating]),
                                 triton=True)
        self.assertEqual([r.status for r in rounds], ["FAIL", "REJECTED", "FAIL", "REJECTED"])
        self.assertEqual(final, text)

    def test_agent_gives_up_leaves_source_untouched(self):
        dst = self.locked_copy("triton/vector_add_bug.py", True)
        rounds, final = run_loop(dst, ScriptedAgent([]), triton=True)
        self.assertEqual([r.status for r in rounds], ["FAIL", "GAVE_UP"])
        self.assertEqual(final, dst.read_text(encoding="utf-8"))

    def test_max_rounds(self):
        dst = self.locked_copy("triton/vector_add_bug.py", True)
        text = dst.read_text(encoding="utf-8")
        rounds, _ = run_loop(dst, ScriptedAgent([text, text, text]), triton=True,
                             max_rounds=2)
        self.assertEqual([r.status for r in rounds], ["FAIL", "FAIL", "FAIL"])

    def test_unparsable_patch_is_reported(self):
        dst = self.locked_copy("triton/vector_add_bug.py", True)
        text = dst.read_text(encoding="utf-8")
        broken = text.replace("out = x - y", "out = = x - y")
        fix = text.replace("out = x - y", "out = x + y")
        rounds, final = run_loop(dst, ScriptedAgent([broken, fix]), triton=True)
        self.assertEqual([r.status for r in rounds], ["FAIL", "ERROR", "FAIL", "PASS"])
        self.assertEqual(final, fix)

    def test_requires_lock(self):
        dst = self.dir / "vector_add_bug.py"
        shutil.copy(EXAMPLES / "triton" / "vector_add_bug.py", dst)
        with self.assertRaises(RuntimeError):
            run_loop(dst, ScriptedAgent([]), triton=True)

    def test_boogie_offbyone_fixed(self):
        dst = self.locked_copy("boogie/offbyone.bpl", False)
        text = dst.read_text(encoding="utf-8")
        fix = (text.replace("while (i <= n)", "while (i < n)")
                   .replace("invariant i <= n + 1;", "invariant i <= n;"))
        rounds, final = run_loop(dst, ScriptedAgent([fix]), triton=False)
        self.assertEqual([r.status for r in rounds], ["FAIL", "PASS"])
        self.assertEqual(final, fix)


if __name__ == "__main__":
    unittest.main()
