"""bug 分类体系可视化前端的测试。

前端（bugs/viewer/）不含写死的数据：分类、样例、代码、触发数据都在运行时读 JSON。这里测三件事：
  - 前端脚本里不出现任何分类标题、节点 id、样例 id 或样例标题；
  - 本地服务（tools/bug_taxonomy_viewer.py）的接口与静态文件；
  - 前端的数据建模（bugs/viewer/model.js），用 node --test 跑；没有 node 时跳过。
"""
import importlib.util
import json
import pathlib
import shutil
import subprocess
import threading
import unittest
import urllib.error
import urllib.request

from boogiefv.bugtax import Taxonomy, check_case, meta

ROOT = pathlib.Path(__file__).parent.parent
VIEWER = ROOT / "bugs" / "viewer"


def load_viewer():
    spec = importlib.util.spec_from_file_location("bug_taxonomy_viewer",
                                                  ROOT / "tools" / "bug_taxonomy_viewer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestNoHardcodedData(unittest.TestCase):
    def test_frontend_scripts_do_not_mention_taxonomy_data(self):
        taxonomy = Taxonomy()
        sources = {name: (VIEWER / name).read_text(encoding="utf-8")
                   for name in ("index.html", "viewer.css", "model.js", "app.js")}
        texts = [text for node in taxonomy.nodes.values() for text in (node.title, node.id)]
        texts += [text for case in taxonomy.cases.values() for text in (case.title, case.id)]
        hits = [f"{name}: {text}" for text in texts for name, src in sources.items() if text in src]
        self.assertEqual(hits, [], "前端里写死了分类体系的数据")

    def test_frontend_reads_the_same_json_files(self):
        for name in ("taxonomy.json", "cases"):
            self.assertIn(name, (VIEWER / "model.js").read_text(encoding="utf-8")
                          + (VIEWER / "app.js").read_text(encoding="utf-8"))


class TestViewerServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.viewer = load_viewer()
        cls.taxonomy = Taxonomy()
        cls.server, cls.cache = cls.viewer.serve(cls.taxonomy, port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=120) as res:
            return res.status, res.headers.get("Content-Type", ""), res.read()

    def test_meta(self):
        status, ctype, body = self.get("/api/meta")
        self.assertEqual(status, 200)
        self.assertIn("json", ctype)
        data = json.loads(body)
        self.assertEqual(data, meta())
        self.assertEqual(data["primary"], "buggy")
        self.assertEqual(data["schedules"], ["sequential", "reverse", "interleaved"])
        self.assertEqual(data["tones"]["buggy"]["static"]["reject"], "good")
        self.assertEqual(data["tones"]["default"]["static"]["pass"], "good")

    def test_check_runs_verifier_and_replay(self):
        status, _, body = self.get("/api/check/ww_scatter")
        self.assertEqual(status, 200)
        verdicts = json.loads(body)["verdicts"]
        self.assertEqual(set(verdicts), {"buggy", "fixed"})
        expected = check_case(self.taxonomy.cases["ww_scatter"])
        for name, verdict in verdicts.items():
            self.assertEqual(verdict["static"], expected[name].static)
            self.assertEqual(verdict["replay"], expected[name].replay)
            self.assertTrue(verdict["ok"])
        # 带 bug 的代码：顺序执行 out[0] = 3，两个 lane 交错时丢一次更新变成 2；
        # 修好的版本在同样数据上的结果作为对照
        self.assertEqual(verdicts["buggy"]["replay"], "race")
        self.assertEqual(set(verdicts["buggy"]["states"]), {"sequential", "reverse", "interleaved"})
        states = verdicts["buggy"]["states"]
        self.assertEqual(states["sequential"]["mem"]["entries"]["200"], 3)
        self.assertEqual(states["interleaved"]["mem"]["entries"]["200"], 2)
        self.assertEqual(verdicts["buggy"]["reference_states"]["sequential"]["mem"]["entries"]["200"], 3)

    def test_check_unknown_case(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/api/check/no_such_case")
        self.assertEqual(ctx.exception.code, 404)

    def test_static_files(self):
        status, _, body = self.get("/bugs/taxonomy.json")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["nodes"]), len(self.taxonomy.nodes))
        status, ctype, body = self.get("/bugs/viewer/index.html")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b'<script type="module" src="app.js">', body)
        # 模块脚本必须以 JavaScript 的 MIME 类型提供，否则浏览器不执行
        for name in ("app.js", "model.js"):
            _, ctype, _ = self.get(f"/bugs/viewer/{name}")
            self.assertIn("javascript", ctype)

    def test_root_redirects_to_the_viewer(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=30) as res:
            self.assertTrue(res.url.endswith("/bugs/viewer/"))
            self.assertIn(b'<script type="module" src="app.js">', res.read())

    def test_path_traversal_is_refused(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/bugs/../../../etc/passwd")
        self.assertEqual(ctx.exception.code, 404)


class TestViewerModel(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "需要 node")
    def test_model(self):
        done = subprocess.run(["node", "--test", "model.test.mjs"], cwd=VIEWER,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
