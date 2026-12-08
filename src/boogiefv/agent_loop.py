"""agent 修复闭环：锁定规约 → 验证 → 结构化反馈 → agent 改实现 → 再验证。

agent 只允许改实现和内部证明提示。补丁落地前先比对规约 hash：只要动了规约
（Boogie++ 的 requires/ensures/签名/assume，Triton 的 docstring 规约行），补丁就被
退回，源文件保持不变，并把"你改了规约"作为反馈交还给 agent；连续被退回或轮数用尽
就停下来交给人。

命令行：
    python -m boogiefv.agent_loop [--triton] [--agent manual|scripted] [--max-rounds N] <文件>
"""
import json
import os
import pathlib
import re
import sys
import urllib.request
from dataclasses import dataclass, field

from .boogie_parser import parse_boogie
from .parser import ParseError
from .speclock import (SpecLockError, boogie_spec_hash, read_lock,
                       triton_spec_hash)
from .triton_frontend import TritonError, translate_triton, verify_triton
from .verify import verify_source


@dataclass
class Round:
    index: int
    status: str          # PASS / FAIL / UNKNOWN / REJECTED / ERROR / GAVE_UP
    feedback: dict = field(default_factory=dict)
    note: str = ""


def spec_hash_of(text: str, triton: bool) -> str:
    if triton:
        return triton_spec_hash(translate_triton(text).spec)
    return boogie_spec_hash(parse_boogie(text))


def build_feedback(report, program=None) -> dict:
    """给 agent 的反馈：验证结论 + 失败项（VC 种类、源码行、反例、前条件是否满足）。"""
    data = report.to_dict()
    failed = [r for r in data["results"] if r["status"] != "valid"]
    return {
        "status": data["status"],
        "spec_version": data["spec_version"],
        "spec_locked": data["spec_locked"],
        "failed": failed,
        "notes": list(program.notes) if program is not None else [],
    }


def verify_text(text: str, triton: bool, lock):
    if triton:
        return verify_triton(text, lock=lock)
    return verify_source(text, lock=lock), None


def run_loop(source_path, agent, *, triton=False, max_rounds=5, lock=True):
    """agent(source_text, feedback) -> 新的 source_text；返回 None 表示放弃。

    返回 (轮次列表, 最终文本)。源文件只在全部通过后才写回。
    """
    path = pathlib.Path(source_path)
    text = path.read_text(encoding="utf-8")
    lock_data = read_lock(path)
    if lock and lock_data is None:
        raise RuntimeError("还没有 lock 文件：规约必须先由人确认并锁定")
    expected = lock_data["spec_version"] if lock_data else None

    rounds = []
    rejected = 0
    for index in range(max_rounds + 1):
        try:
            report, program = verify_text(text, triton, expected)
        except SpecLockError as e:  # 起始文件本身就不符合 lock
            rounds.append(Round(index, "ERROR", {}, f"起始文件的规约与 lock 不一致：{e}"))
            return rounds, text
        except (ParseError, TritonError) as e:
            feedback = {"status": "ERROR", "error": f"解析失败：{e}"}
            rounds.append(Round(index, "ERROR", feedback))
        else:
            feedback = build_feedback(report, program)
            rounds.append(Round(index, report.status, feedback))
            if report.status == "PASS":
                break
        if index == max_rounds:
            break
        patch = agent(text, feedback)
        if patch is None:
            rounds.append(Round(index + 1, "GAVE_UP", {}, "agent 放弃"))
            break
        try:
            patch_spec = spec_hash_of(patch, triton)
        except (ParseError, TritonError) as e:
            rounds.append(Round(index + 1, "ERROR", {"status": "ERROR", "error": f"补丁无法解析：{e}"}))
            continue
        if expected is not None and patch_spec != expected:
            rejected += 1
            rounds.append(Round(index + 1, "REJECTED", {
                "status": "REJECTED",
                "error": "补丁改动了规约，已退回；只能修改实现和内部证明提示。",
                "expected_spec_version": expected,
                "patch_spec_version": patch_spec,
            }))
            if rejected >= 2:
                break
            continue
        text = patch
    return rounds, text


class ScriptedAgent:
    """按顺序吐出预先准备好的补丁，用于测试和演示。"""

    def __init__(self, patches):
        self.patches = list(patches)
        self.calls = 0

    def __call__(self, source, feedback):
        self.calls += 1
        if not self.patches:
            return None
        return self.patches.pop(0)


class ManualAgent:
    """把反馈打印出来，等人在编辑器里改好文件后回车继续。"""

    def __init__(self, path):
        self.path = pathlib.Path(path)

    def __call__(self, source, feedback):
        print(json.dumps(feedback, ensure_ascii=False, indent=2))
        answer = input(f"修改 {self.path} 后按回车继续，输入 q 放弃：").strip()
        if answer.lower() == "q":
            return None
        return self.path.read_text(encoding="utf-8")


SYSTEM_PROMPT = """你是一个负责修复代码的 agent。输入是一个带规约的程序和一次形式化验证的失败反馈。
规则：
1. 只修改实现和内部证明提示（循环不变式等）。
2. 绝对不要修改规约：Triton 内核 docstring 里的 requires / ensures / assumes / size / const / pointers 行，
   Boogie++ 的 requires / ensures 子句和 assume 语句都不许动。
3. 反馈里的 counterexample 是求解器给出的具体输入，line 是失败位置，vc_kind 说明是哪一类验证条件。
4. 输出修改后的完整文件内容，放在一个代码块里，不要输出别的解释。"""


def extract_code(text: str) -> str:
    match = re.search(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    return match.group(1) if match else text


class AnthropicAgent:
    """通过 Anthropic 兼容接口调用模型（环境变量 ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN / ANTHROPIC_MODEL）。"""

    def __init__(self, model=None, max_tokens=4096, timeout=120):
        self.base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        self.token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or "claude-sonnet-4-5"
        self.max_tokens = max_tokens
        self.timeout = timeout

    def __call__(self, source, feedback):
        if not self.token:
            raise RuntimeError("没有 ANTHROPIC_AUTH_TOKEN，无法调用模型")
        user = ("当前文件：\n```\n" + source + "\n```\n\n验证反馈：\n```json\n"
                + json.dumps(feedback, ensure_ascii=False, indent=2) + "\n```")
        body = {"model": self.model, "max_tokens": self.max_tokens,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user}]}
        request = urllib.request.Request(
            f"{self.base}/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={"content-type": "application/json",
                     "x-api-key": self.token,
                     "authorization": f"Bearer {self.token}",
                     "anthropic-version": "2023-06-01"},
            method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        text = "".join(block.get("text", "") for block in data.get("content", []))
        return extract_code(text)


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    triton = "--triton" in argv
    agent_kind = "manual"
    max_rounds = 5
    if "--agent" in argv:
        i = argv.index("--agent")
        agent_kind = argv[i + 1]
        del argv[i:i + 2]
    if "--max-rounds" in argv:
        i = argv.index("--max-rounds")
        max_rounds = int(argv[i + 1])
        del argv[i:i + 2]
    argv = [arg for arg in argv if arg != "--triton"]
    if len(argv) != 1:
        print(__doc__)
        return 2
    path = pathlib.Path(argv[0])
    if agent_kind == "manual":
        agent = ManualAgent(path)
    elif agent_kind == "anthropic":
        agent = AnthropicAgent()
    else:
        print(f"未知的 agent 类型: {agent_kind}")
        return 2
    try:
        rounds, final_text = run_loop(path, agent, triton=triton, max_rounds=max_rounds)
    except RuntimeError as e:
        print(str(e))
        return 2
    for r in rounds:
        detail = r.note or (r.feedback.get("error", "") if r.feedback else "")
        print(f"第 {r.index} 轮: {r.status} {detail}")
    passed = rounds and rounds[-1].status == "PASS"
    if passed:
        path.write_text(final_text, encoding="utf-8")
        print(f"验证通过，已写回 {path}")
    else:
        print("未通过，源文件保持不变，需要人工介入")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
