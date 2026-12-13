"""bug 分类体系：自顶向下的缺陷分类，叶子节点挂具体样例。

bugs/taxonomy.json 描述分类节点：id、title、parents（可以有多个，形成有向无环图）、description；
叶子节点用 cases 列出样例 id。bugs/cases/<样例 id>/case.json 描述一个样例：带 bug 的代码、
修好的代码、触发数据（args / grid / buffers，以及固定并发顺序用的 order）和预期结论——
验证器的静态结论，以及在触发数据上按固定调度重放的结论。

对每个样例可以问两个问题：
  静态：验证器对带 bug 的代码怎么判（检出 / 漏检 / 前端拒绝 / 未知）？
  重放：在会出错的数据上、按固定下来的并发顺序真正执行一遍，会发生什么？
两者对不上（静态判 PASS、重放却出错）就是验证器查不出来的 bug 类型。
"""

import json
import math
import os
import pathlib
from dataclasses import dataclass, field
from fractions import Fraction

from .interp import Map, Unsupported
from .parser import ParseError
from .pyfront import PythonError, verify_python
from .schedule import SCHEDULES, ScheduleError, replay, same_state
from .triton import TritonError, verify_triton

DEFAULT_ROOT = pathlib.Path(os.environ.get("BOOGIEFV_BUGS")
                            or pathlib.Path(__file__).resolve().parents[2] / "bugs")

ARTIFACTS = ("buggy", "fixed", "strict")
FRONTENDS = ("triton", "python")
STATIC_LABELS = {"reject": "拒收", "pass": "通过", "unknown": "未知", "frontend": "前端拒绝",
                 "error": "错误"}
BUGGY_LABELS = {"reject": "检出", "pass": "漏检", "unknown": "未知", "frontend": "前端拒绝",
                "error": "错误"}


REPLAY_LABELS = {"assert": "断言失败", "postcondition": "后条件不成立", "precondition": "前提不成立",
                 "race": "结果依赖调度", "wrong": "结果与修好的版本不同", "diverge": "不终止",
                 "ok": "正常", "unsupported": "无法重放"}
ARTIFACT_LABELS = {"buggy": "带 bug 的代码", "fixed": "修好的代码", "strict": "只补全规约"}
# 结论的色调：前端按它上色，自己不判断好坏。带 bug 的代码被拒收是"好"（查出来了），
# 修好的代码通过才是"好"。
TONES = {"reject": "good", "pass": "bad", "frontend": "warn", "unknown": "warn", "error": "bad"}
FIXED_TONES = {"pass": "good", "reject": "bad", "frontend": "bad", "unknown": "warn", "error": "bad"}
REPLAY_TONES = {"ok": "good", "assert": "bad", "postcondition": "bad", "race": "bad", "wrong": "bad",
                "diverge": "bad", "precondition": "warn", "unsupported": "dim"}


def static_label(artifact: str, verdict: str) -> str:
    """带 bug 的代码看"检出 / 漏检"，修好的代码看"通过 / 拒收"。"""
    return (BUGGY_LABELS if artifact == "buggy" else STATIC_LABELS).get(verdict, verdict)


def meta() -> dict:
    """前端要用的显示文字：结论代码 -> 文字、制品名 -> 文字、调度名。都取自这里的常量。"""
    return {"artifacts": ARTIFACT_LABELS, "static": STATIC_LABELS, "buggy_static": BUGGY_LABELS,
            "replay": REPLAY_LABELS, "schedules": list(SCHEDULES),
            "primary": "buggy", "reference": "fixed",
            "tones": {"buggy": {"static": TONES, "replay": REPLAY_TONES},
                      "default": {"static": FIXED_TONES, "replay": REPLAY_TONES}}}


@dataclass
class Case:
    """一个具体样例：带 bug 的代码、修好的代码、触发数据、预期结论。"""
    id: str
    title: str
    frontend: str
    buggy: pathlib.Path
    fixed: pathlib.Path
    strict: pathlib.Path = None     # 可选：代码不变、只补强规约（用来说明"漏检是因为规约太弱"）
    note: str = ""
    trigger: dict = field(default_factory=dict)   # 各份代码共用的触发数据
    triggers: dict = field(default_factory=dict)  # 某份代码单独用的触发数据（按制品名）
    expect: dict = field(default_factory=dict)    # {制品名: {"static": …, "replay": …}}

    def source(self, artifact: str) -> str:
        path = getattr(self, artifact)
        return path.read_text(encoding="utf-8") if path else ""

    def trigger_for(self, artifact: str) -> dict:
        return self.triggers.get(artifact, self.trigger)


@dataclass
class Node:
    """一个分类节点。叶子节点（没有子节点）用 cases 挂样例。"""
    id: str
    title: str
    parents: list = field(default_factory=list)
    description: str = ""
    cases: list = field(default_factory=list)


@dataclass
class Verdict:
    """验证器与重放对一份代码的结论。"""
    static: str                 # reject | pass | unknown | frontend | error
    detail: str = ""
    replay: str = ""            # assert | postcondition | precondition | race | wrong | diverge | ok | unsupported
    replay_detail: str = ""
    ok: bool = True             # 与 case.json 里的预期是否一致
    states: dict = field(default_factory=dict)            # {调度名: 最终状态}（要 with_states）
    reference_states: dict = field(default_factory=dict)  # 修好的版本在同一触发数据上的最终状态


@dataclass
class Replay:
    """一次重放的结论。"""
    outcome: str
    detail: str = ""
    state: dict = None                 # sequential 调度下的最终状态
    runs: dict = field(default_factory=dict)   # {调度名: Run}


def static_verdict(frontend: str, source: str, timeout_ms: int = 10000):
    """验证器对一份代码的结论：(static, 说明)。"""
    try:
        if frontend == "triton":
            report, _ = verify_triton(source, timeout_ms)
        elif frontend == "python":
            report, _ = verify_python(source, timeout_ms)
        else:
            return "error", f"未知的前端 {frontend}"
    except (TritonError, PythonError, ParseError) as e:
        return "frontend", str(e)
    except Exception as e:   # 求解器崩溃等意外情况：如实记下来
        return "error", f"{type(e).__name__}: {e}"
    if report.status == "FAIL":
        first = next(r for r in report.results if r.status == "invalid")
        return "reject", f"{first.vc.kind}：{first.vc.description}"
    if report.status == "UNKNOWN":
        return "unknown", next((r.reason for r in report.results if r.status == "unknown"), "")
    return "pass", ""


def _failure_text(failure) -> str:
    where = f"，{failure.unit[0]} 的 (pid, lane) = {failure.unit[1]}" if failure.unit else ""
    return f"{failure.kind} 不成立{where}：{failure.text[:90]}"


def replay_verdict(frontend: str, source: str, trigger: dict, reference: dict = None) -> Replay:
    """在触发数据上按每种调度各执行一遍，给出结论。

    reference 是修好的版本在同样触发数据上的最终状态；给出时用来判断"结果算错了"。
    """
    try:
        runs = replay(frontend, source, trigger)
    except (TritonError, PythonError, ParseError, ScheduleError, Unsupported) as e:
        return Replay("unsupported", str(e))
    states = [run.state for run in runs.values()]
    if any(run.diverged for run in runs.values()):
        return Replay("diverge", "执行超过步数上限，循环没有结束", runs=runs)
    order_dependent = any(not same_state(states[0], s) for s in states[1:])
    for kind in ("precondition", "assert", "postcondition"):
        failure = next((f for run in runs.values() for f in run.failures if f.kind == kind), None)
        if failure:
            # 前提不成立、断言失败优先；后条件不成立可能只是竞争的表现，所以"结果依赖调度"排在它前面
            if kind != "postcondition" or not order_dependent:
                return Replay(kind, _failure_text(failure), runs["sequential"].state, runs)
    if order_dependent:
        return Replay("race", "不同调度下最终内存不同", states[0], runs)
    if reference is not None and not same_state(states[0], reference):
        return Replay("wrong", "最终状态与修好的版本不同", states[0], runs)
    return Replay("ok", "", states[0], runs)


def _json_value(value):
    if isinstance(value, Map):
        return {"default": _json_value(value.default),
                "entries": {str(k): _json_value(v) for k, v in value.entries.items()}}
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, Fraction):
        try:
            return float(value)
        except OverflowError:
            return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    return str(value)


def serialize_state(state: dict) -> dict:
    """最终状态 -> JSON 友好的结构：map 变成 {"default": …, "entries": {地址: 值}}。"""
    return {name: _json_value(value) for name, value in state.items()}


def check_case(case: Case, timeout_ms: int = 10000, with_replay: bool = True,
               with_states: bool = False) -> dict:
    """验证并重放一个样例的三份代码，返回 {制品名: Verdict}。

    with_states=True 时把每种调度下的最终状态也带上（前端画"不同调度下内存哪里不同"用）。
    """
    sources = {name: case.source(name) for name in ARTIFACTS if getattr(case, name)}
    verdicts = {name: Verdict(*static_verdict(case.frontend, src, timeout_ms))
                for name, src in sources.items()}

    def record(name, result):
        verdict = verdicts[name]
        verdict.replay, verdict.replay_detail = result.outcome, result.detail
        if with_states:
            verdict.states = {sched: serialize_state(run.state) for sched, run in result.runs.items()}

    if with_replay:
        if "fixed" in sources:
            record("fixed", replay_verdict(case.frontend, sources["fixed"],
                                           case.trigger_for("fixed")))
        for name in ("buggy", "strict"):
            if name not in sources:
                continue
            trigger = case.trigger_for(name)
            # "结果算错了"要拿修好的版本在同一份触发数据上跑一遍来比
            reference = None
            if "fixed" in sources:
                fixed = replay_verdict(case.frontend, sources["fixed"], trigger)
                reference = fixed.state if fixed.outcome == "ok" else None
                if with_states:
                    verdicts[name].reference_states = {
                        sched: serialize_state(run.state) for sched, run in fixed.runs.items()}
            record(name, replay_verdict(case.frontend, sources[name], trigger, reference))
    for name, verdict in verdicts.items():
        expect = case.expect.get(name, {})
        verdict.ok = (verdict.static == expect.get("static")
                      and (not with_replay or verdict.replay == expect.get("replay")))
    return verdicts


def explore_case(case: Case, artifact: str = "buggy", max_explored: int = 2000):
    """穷举一个样例某份代码的交错（只支持 Triton）。返回 explore.Exploration；不支持时返回 None。

    参与穷举的 lane 取触发数据里的 explore 或 order，没有就取第一个内核的前几个 lane。
    """
    from .explore import explore_triton
    if case.frontend != "triton":
        return None
    return explore_triton(case.source(artifact), case.trigger_for(artifact),
                          max_explored=max_explored)


class Taxonomy:
    """缺陷分类体系：分类节点（DAG）+ 样例。"""

    def __init__(self, root=None):
        self.root = pathlib.Path(root) if root else DEFAULT_ROOT
        self.repo = self.root.parent
        data = json.loads((self.root / "taxonomy.json").read_text(encoding="utf-8"))
        self.nodes = {}
        for item in data["nodes"]:
            node = Node(item["id"], item["title"], list(item.get("parents", [])),
                        item.get("description", ""), list(item.get("cases", [])))
            self.nodes[node.id] = node
        self.cases = {}
        for node in self.nodes.values():
            for case_id in node.cases:
                if case_id not in self.cases:
                    self.cases[case_id] = self._load_case(case_id)

    def _load_case(self, case_id: str) -> Case:
        directory = self.root / "cases" / case_id
        data = json.loads((directory / "case.json").read_text(encoding="utf-8"))

        def path(key):
            value = data.get(key)
            if not value:
                return None
            local = directory / value
            return local if local.exists() else self.repo / value

        # trigger 可以是各份代码共用的一份，也可以按制品名分开给（修好的版本换了输入时）
        trigger = data.get("trigger", {})
        return Case(case_id, data.get("title", case_id), data.get("frontend", "triton"),
                    path("buggy"), path("fixed"), path("strict"), data.get("note", ""),
                    {k: v for k, v in trigger.items() if k not in ARTIFACTS},
                    {k: v for k, v in trigger.items() if k in ARTIFACTS},
                    data.get("expect", {}))

    def roots(self) -> list:
        return [n for n in self.nodes.values() if not n.parents]

    def children(self, node_id: str) -> list:
        return sorted((n for n in self.nodes.values() if node_id in n.parents), key=lambda n: n.id)

    def leaves(self) -> list:
        return [n for n in self.nodes.values() if not self.children(n.id)]

    def problems(self) -> list:
        """结构上的问题（重复 id、悬空的父节点、成环、样例缺失……）；没有问题时返回空列表。"""
        issues = []
        seen = set()
        for item in json.loads((self.root / "taxonomy.json").read_text(encoding="utf-8"))["nodes"]:
            if item["id"] in seen:
                issues.append(f"节点 id 重复：{item['id']}")
            seen.add(item["id"])
        for node in self.nodes.values():
            for parent in node.parents:
                if parent not in self.nodes:
                    issues.append(f"{node.id} 的父节点 {parent} 不存在")
            if node.cases and self.children(node.id):
                issues.append(f"{node.id} 既是叶子（挂了样例）又有子节点")
            if not node.cases and not self.children(node.id) and not node.description:
                issues.append(f"{node.id} 是叶子但既没有样例也没有说明")
        for node in self.nodes.values():   # 找环：从每个节点出发沿父节点走，看能不能走回自己
            seen, stack = set(), [node.id]
            while stack:
                current = self.nodes.get(stack.pop())
                if current is None:
                    continue
                for parent in current.parents:
                    if parent == node.id:
                        issues.append(f"分类成环：{node.id}")
                    if parent not in seen:
                        seen.add(parent)
                        stack.append(parent)
        used = {case_id for node in self.nodes.values() for case_id in node.cases}
        for case_id, case in self.cases.items():
            for artifact in ("buggy", "fixed"):
                if not getattr(case, artifact):
                    issues.append(f"样例 {case_id} 缺少 {artifact}")
                elif not getattr(case, artifact).exists():
                    issues.append(f"样例 {case_id} 的 {artifact} 文件不存在：{getattr(case, artifact)}")
            if case.strict and not case.strict.exists():
                issues.append(f"样例 {case_id} 的 strict 文件不存在：{case.strict}")
            if case.frontend not in FRONTENDS:
                issues.append(f"样例 {case_id} 的前端 {case.frontend} 不认识")
            for artifact in ARTIFACTS:
                if getattr(case, artifact) and artifact not in case.expect:
                    issues.append(f"样例 {case_id} 没有给出 {artifact} 的预期结论")
                else:
                    for key, table in (("static", STATIC_LABELS), ("replay", REPLAY_LABELS)):
                        value = case.expect.get(artifact, {}).get(key)
                        if value is not None and value not in table:
                            issues.append(f"样例 {case_id} 的 {artifact}.{key} = {value} 不认识")
        for directory in sorted((self.root / "cases").iterdir()):
            if directory.name not in used:
                issues.append(f"样例 {directory.name} 没有被任何叶子节点引用")
        return issues

    def render(self, results: dict = None) -> list:
        """分类树；results 给出 {样例 id: {制品名: Verdict}} 时在样例后面标出结论。"""
        lines, shown = [], set()

        def case_line(case_id, prefix):
            case = self.cases[case_id]
            text = f"{prefix}· {case.title}"
            if results and case_id in results:
                marks = []
                for artifact, verdict in results[case_id].items():
                    label = static_label(artifact, verdict.static)
                    if verdict.replay:
                        label += f" / 重放 {REPLAY_LABELS.get(verdict.replay, verdict.replay)}"
                    marks.append(f"{artifact}: {label}{'' if verdict.ok else '（与预期不符）'}")
                text += "  [" + "；".join(marks) + "]"
            lines.append(text)

        def walk(node, prefix, last):
            lines.append(f"{prefix}{'└─ ' if last else '├─ '}{node.title}（{node.id}）")
            if node.id in shown:
                lines.append(f"{prefix}{'   ' if last else '│  '}   ↳ 前面已经出现过")
                return
            shown.add(node.id)
            kids = self.children(node.id)
            items = [("node", kid) for kid in kids] + [("case", c) for c in node.cases]
            for i, (kind, item) in enumerate(items):
                tail = i == len(items) - 1
                child = prefix + ("   " if last else "│  ")
                if kind == "node":
                    walk(item, child, tail)
                else:
                    case_line(item, child + ("└─ " if tail else "├─ "))
            if not items:
                lines.append(f"{prefix}{'   ' if last else '│  '}   （暂无样例）")

        roots = sorted(self.roots(), key=lambda n: n.id)
        for i, node in enumerate(roots):
            walk(node, "", i == len(roots) - 1)
        return lines


def summarize(results: dict) -> dict:
    """按带 bug 代码的静态结论汇总：{检出 / 前端拒绝 / 未知 / 漏检 / 错误: 个数}。"""
    counts = {label: 0 for label in BUGGY_LABELS.values()}
    for verdicts in results.values():
        counts[BUGGY_LABELS.get(verdicts["buggy"].static, "错误")] += 1
    return counts
