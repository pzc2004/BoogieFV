#!/usr/bin/env python3
"""在 dsh 里跑一遍交付闸门：规约是对的，内核把 x + y 写成了 x - y，模型修好并交付。

    python3 docs/demos/dsh/run_demo.py            # 需要装好 dsh、tools/dsh/node_modules 指向它的 node_modules
    python3 docs/demos/dsh/run_demo.py --keep     # 结束后保留工作目录

模型经本机网关访问（环境变量 BOOGIEFV_LLM_TOKEN；地址与模型可用 DSH_DEMO_BASE_URL /
DSH_DEMO_MODEL 覆盖）。工作目录里只有一份 vector_add_bug.py；模型在 dsh 里调 boogiefv_verify、
boogiefv_request_lock、boogiefv_deliver。boogiefv_request_lock 是这个演示里代替人敲
/boogiefv-lock 的脚本（auto_lock.ts）。
"""
import argparse
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[3]
TASK = ("当前目录的 vector_add_bug.py 是一个带 triton-fv 规约的 Triton 内核：规约是对的，"
        "内核体把加法写成了减法。请按规约修好它。先调 boogiefv_verify(path=\"vector_add_bug.py\")；"
        "它返回 UNLOCKED 时把规约行原样列出来，再调 boogiefv_request_lock(path=\"vector_add_bug.py\") 请人锁定"
        "（这一步由脚本代替人敲 /boogiefv-lock）；锁定后只改内核体，每次改动后都调 boogiefv_verify；"
        "PASS 后调 boogiefv_deliver 交付。")
PROFILE = """- id: llm-pi-ai
  config:
    providers:
      local-gateway:
        apiKeyEnv: BOOGIEFV_LLM_TOKEN
        api: anthropic-messages
        baseURL: {base_url}
        models:
          - id: {model}
- id: agent-default-model
  config:
    provider: local-gateway
    model: {model}
- insert:
    - id: boogiefv-tool
      name: {tool}
      config:
        projectDir: {repo}
- insert:
    - id: kb-auto-lock
      name: {auto_lock}
"""
PACKAGE = {"name": "dsh-profile-headless", "private": True, "dependencies": {},
           "dsh": {"profile": {"bundles": ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-headless"]}}}


def write_profile(home: pathlib.Path, tool: pathlib.Path, auto_lock: pathlib.Path) -> None:
    profile = home / "profiles" / "gate"
    profile.mkdir(parents=True)
    (profile / "cordis.yml").write_text("[]\n", encoding="utf-8")
    (profile / "package.json").write_text(json.dumps(PACKAGE, indent=2) + "\n", encoding="utf-8")
    (profile / "pnpm-workspace.yaml").write_text("packages:\n  - .\n\nnodeLinker: hoisted\nautoInstallPeers: false\n",
                                                encoding="utf-8")
    (profile / "cordis.patch.yml").write_text(PROFILE.format(
        base_url=os.environ.get("DSH_DEMO_BASE_URL", "http://127.0.0.1:8787"),
        model=os.environ.get("DSH_DEMO_MODEL", "minimax-deepseek-flash"),
        tool=tool, repo=REPO, auto_lock=auto_lock), encoding="utf-8")


def show(events: list) -> None:
    """把 dsh 的事件流压成一份可读的记录。"""
    for e in events:
        kind = e.get("type")
        if kind == "tool_call":
            print(f"\n▶ {e['tool']} {json.dumps(e.get('input'), ensure_ascii=False)[:400]}")
        elif kind == "tool_result":
            text = str(e.get("result"))
            print("  " + "\n  ".join(text[:700].splitlines()))
        elif kind == "text":
            print("\n" + e["text"])
        elif kind == "status" and e.get("phase") == "turn_end":
            print(f"\n—— 第 {e['turn']} 轮结束 ——")
        elif kind == "final":
            print("\n最终答复：" + str(e.get("text")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsh", default="dsh", help="dsh 的启动命令（可以带参数）")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    root = pathlib.Path(tempfile.mkdtemp(prefix="bfv-dsh-demo-"))
    work, home, plugin = root / "work", root / "home", root / "plugin"
    work.mkdir()
    plugin.mkdir()
    shutil.copy(REPO / "examples" / "triton" / "vector_add_bug.py", work / "vector_add_bug.py")
    shutil.copy(REPO / "docs" / "demos" / "dsh" / "auto_lock.ts", plugin / "auto_lock.ts")
    os.symlink(REPO / "tools" / "dsh" / "node_modules", plugin / "node_modules")   # 让 auto_lock.ts 能 import dsh
    write_profile(home, REPO / "tools" / "dsh" / "boogiefv-tool.ts", plugin / "auto_lock.ts")
    log = work / "events.jsonl"
    print(f"工作目录：{work}\n任务：{TASK}\n")
    try:
        with open(log, "w", encoding="utf-8") as out:
            code = subprocess.call(shlex.split(args.dsh) + ["--profile", "gate", "--json", "--permission-mode",
                                                           "workspace-write", "--approval-policy", "never", TASK],
                                   cwd=work, env=dict(os.environ, DSH_HOME=str(home)), stdout=out, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        print(f"超时（{args.timeout} 秒）")
        return 1
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    show(events)
    state_file = work / "vector_add_bug.py.bfv-state.json"
    state = json.loads(state_file.read_text(encoding="utf-8"))["state"] if state_file.exists() else "（没有状态文件）"
    print(f"\n闸门状态：{state}；dsh 退出码：{code}")
    if not args.keep:
        shutil.rmtree(root, ignore_errors=True)
    else:
        print(f"事件流：{log}")
    return 0 if state == "delivered" else 1


if __name__ == "__main__":
    sys.exit(main())
