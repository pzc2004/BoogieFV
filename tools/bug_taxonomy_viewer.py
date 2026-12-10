"""bug 分类体系的可视化前端：本地起一个静态服务，外加两个接口。

    uv run python tools/bug_taxonomy_viewer.py              # http://127.0.0.1:8765/bugs/viewer/
    uv run python tools/bug_taxonomy_viewer.py --port 9000

前端（bugs/viewer/）不含任何写死的数据：分类树、样例、代码、触发数据都在运行时读
bugs/taxonomy.json 和 bugs/cases/*/case.json——和 Python 侧读的是同一份文件。

静态文件从仓库根目录提供。接口：
    GET /api/meta             结论代码、制品名、调度名 -> 显示用的文字（取自 bugtax.py 的常量）
    GET /api/check/<样例 id>  现场跑一遍验证器与触发数据重放，返回结论和每种调度下的最终状态；
                              加 ?refresh=1 忽略缓存

只监听 127.0.0.1。
"""
import argparse
import json
import pathlib
import sys
import threading
from dataclasses import asdict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from boogiefv.bugtax import Taxonomy, check_case, meta  # noqa: E402


def make_handler(taxonomy, cache, lock):
    """cache: {样例 id: {制品名: Verdict}}；lock 串行化验证（求解器不并发）。"""

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT), **kwargs)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/api/meta":
                return self._json(200, meta())
            if url.path.startswith("/api/check/"):
                return self._check(unquote(url.path[len("/api/check/"):]),
                                   parse_qs(url.query))
            if url.path == "/":
                self.send_response(302)
                self.send_header("Location", "/bugs/viewer/")
                return self.end_headers()
            return super().do_GET()

        def _check(self, case_id, query):
            case = taxonomy.cases.get(case_id)
            if case is None:
                return self._json(404, {"error": f"没有这个样例：{case_id}"})
            with lock:
                if case_id not in cache or query.get("refresh") == ["1"]:
                    cache[case_id] = check_case(case, with_states=True)
                verdicts = cache[case_id]
            return self._json(200, {"id": case_id,
                                    "verdicts": {name: asdict(v) for name, v in verdicts.items()}})

        def _json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, fmt, *args):   # 不刷访问日志
            pass

    return Handler


def serve(taxonomy, host="127.0.0.1", port=8765):
    """起服务（不进入 serve_forever），返回 (server, cache)。"""
    cache, lock = {}, threading.Lock()
    server = ThreadingHTTPServer((host, port), make_handler(taxonomy, cache, lock))
    return server, cache


def main():
    parser = argparse.ArgumentParser(description="bug 分类体系的可视化前端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    taxonomy = Taxonomy(ROOT / "bugs")
    issues = taxonomy.problems()
    if issues:
        for issue in issues:
            print(f"结构问题：{issue}")
        return 1
    server, _ = serve(taxonomy, args.host, args.port)
    print(f"http://{args.host}:{args.port}/bugs/viewer/   （Ctrl+C 结束）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
