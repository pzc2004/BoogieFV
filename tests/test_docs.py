"""文档里的数字和代码对得上。

README、REPORT、docs/design.md 里手写的数字（测试数、分类体系的节点 / 叶子 / 样例数、
示例文件数与通过数）改代码后不会自动更新，这里把它们钉住；README 的验证流程图里点名的
模块也检查存在。
"""
import pathlib
import re
import unittest

from boogiefv.bugtax import Taxonomy
from boogiefv.pyfront import PythonError, verify_python
from boogiefv.triton import TritonError, verify_triton

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ("README.md", "REPORT.md", "docs/design.md")


def docs():
    return {name: (ROOT / name).read_text(encoding="utf-8") for name in DOCS}


def numbers(text, pattern):
    return [int(m) for m in re.findall(pattern, text)]


class TestDocNumbers(unittest.TestCase):
    def test_unit_test_count(self):
        actual = unittest.defaultTestLoader.discover(str(ROOT / "tests")).countTestCases()
        found = False
        for name, text in docs().items():
            stated = numbers(text, r"(\d+)\s*个(?:单元)?测试")
            found = found or bool(stated)
            self.assertEqual(set(stated), {actual}, f"{name} 里的测试数与实际不符（实际 {actual}）")
        self.assertTrue(found, "文档里没有写测试数")

    def test_taxonomy_counts(self):
        taxonomy = Taxonomy()
        expected = {r"(\d+)\s*个(?:分类)?节点": len(taxonomy.nodes),
                    r"(\d+)\s*个叶子": len(taxonomy.leaves()),
                    r"(\d+)\s*个样例": len(taxonomy.cases)}
        for name, text in docs().items():
            for pattern, actual in expected.items():
                for stated in numbers(text, pattern):
                    self.assertEqual(stated, actual, f"{name}：{pattern} 与实际不符（实际 {actual}）")

    def test_example_file_counts(self):
        counts = {"triton": len(list((ROOT / "examples/triton").glob("*.py"))),
                  "python": len(list((ROOT / "examples/python").glob("*.py"))),
                  "boogie": len(list((ROOT / "examples/boogie").glob("*.bpl")))}
        patterns = {"triton": r"examples/triton/` 下 (\d+) 个内核文件",
                    "python": r"examples/python/` 下 (\d+) 个函数文件",
                    "boogie": r"examples/boogie/` 下 (\d+) 个"}
        for name, text in docs().items():
            for key, pattern in patterns.items():
                for stated in numbers(text, pattern):
                    self.assertEqual(stated, counts[key], f"{name}：examples/{key} 的文件数不符")

    def test_example_verdicts(self):
        """文档里"多少个验证通过、多少个故意写错"的数字，和实际跑一遍的结果一致。"""
        triples = set()
        for folder, verify in (("triton", verify_triton), ("python", verify_python)):
            total = passed = 0
            for path in sorted((ROOT / "examples" / folder).glob("*.py")):
                total += 1
                try:
                    report, _ = verify(path.read_text(encoding="utf-8"))
                    passed += report.status == "PASS"
                except (TritonError, PythonError):
                    pass   # 前端拒绝也算拒收
            triples.add((total, passed, total - passed))
        pattern = r"(\d+) 个[^。；\n]{0,24}?(\d+) 个验证通过[^。；\n]{0,60}?[，,]\s*(?:另外)?(\d+) 个"
        found = False
        for name, text in docs().items():
            for triple in re.findall(pattern, text):
                found = True
                self.assertIn(tuple(int(n) for n in triple), triples,
                              f"{name}：{triple} 与实际不符（实际 {sorted(triples)}）")
        self.assertTrue(found, "文档里没有写示例的通过数")


def section(text, start, end):
    """文档里从 start 标记到 end 标记之间的正文。"""
    return text.split(start, 1)[1].split(end, 1)[0]


class TestRecordedResults(unittest.TestCase):
    """GPU 对照与变异测试的历史结果：文档里引用的数字与 docs/*-output.txt 的记录一致。"""

    SECTIONS = {
        "README.md": (("## GPU 对照测试", "## 变异测试"), ("## 变异测试", "## 规约锁定与 agent 权限")),
        "REPORT.md": (("### 6.3 GPU 对照", "### 6.4 变异测试"), ("### 6.4 变异测试", "### 6.5")),
        "docs/design.md": (("### GPU 对照测试", "### 变异测试"), ("### 变异测试", "### 后续 benchmark")),
    }

    def test_gpu_diff_and_mutation_numbers(self):
        mutation = (ROOT / "docs/mutation-output.txt").read_text(encoding="utf-8")
        gpu = (ROOT / "docs/gpu-diff-output.txt").read_text(encoding="utf-8")
        row = re.search(r"^合计\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", mutation, re.M)
        self.assertIsNotNone(row, "docs/mutation-output.txt 里没有合计行")
        total, rejected, frontend, timeout, survived = (int(g) for g in row.groups())
        groups = int(re.search(r"共 (\d+) 组", gpu).group(1))
        gpu_patterns = {r"共 (\d+) 组": {groups}}
        mutation_patterns = {
            r"(\d+) 个变异体": {total},
            r"(\d+) 个(?:被验证器给出反例)?拒收": {rejected},
            r"(\d+) 个(?:被)?前端拒绝": {frontend},
            r"(\d+) 个漏过": {survived},
            r"\| 拒收 \| (\d+) \|": {rejected},
            r"\| 前端 \| (\d+) \|": {frontend},
            r"\| 超时 \| (\d+) \|": {timeout},
            r"\| 漏过 \| (\d+) \|": {survived},
        }
        for name, text in docs().items():
            (gpu_start, gpu_end), (mut_start, mut_end) = self.SECTIONS[name]
            for part, patterns in ((section(text, gpu_start, gpu_end), gpu_patterns),
                                   (section(text, mut_start, mut_end), mutation_patterns)):
                stated = {pattern: numbers(part, pattern) for pattern in patterns}
                self.assertTrue(any(stated.values()), f"{name} 的这一节没有引用任何数字")
                for pattern, values in stated.items():
                    for number in values:
                        self.assertIn(number, patterns[pattern],
                                      f"{name}：{pattern} 与记录不符（记录 {sorted(patterns[pattern])}）")


class TestFlowDiagram(unittest.TestCase):
    def test_named_modules_exist(self):
        """README 验证流程图里每一格点名的模块都在 src/boogiefv/ 下。"""
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        block = text.split("## 验证流程", 1)[1].split("```", 2)[1]
        names = set()
        for line in block.splitlines():
            if "←" not in line:
                continue
            names.update(re.findall(r"[A-Za-z_][\w/]*\.py|[A-Za-z_]\w*/", line.split("←", 1)[1]))
        self.assertIn("vcgen.py", names)
        for name in sorted(names):
            self.assertTrue((ROOT / "src/boogiefv" / name.rstrip("/")).exists(),
                            f"流程图点名的模块不存在：{name}")


if __name__ == "__main__":
    unittest.main()
