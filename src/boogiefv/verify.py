"""验证流程编排：源码 → 解析 → VC 生成 → 逐条求解 → 总体结论。"""
from .boogie_parser import looks_like_boogie, parse_boogie
from .parser import parse
from .solver import solve_vc
from .vcgen import generate_vcs


class Report:
    def __init__(self, results):
        self.results = results  # list[VCResult]

    @property
    def status(self) -> str:
        if any(r.status == "invalid" for r in self.results):
            return "FAIL"
        if any(r.status == "unknown" for r in self.results):
            return "UNKNOWN"
        return "PASS"


def verify_source(text: str, timeout_ms: int = 10000) -> Report:
    program = parse_boogie(text) if looks_like_boogie(text) else parse(text)
    vcs = generate_vcs(program)
    results = [solve_vc(vc, timeout_ms, refine_with=program.pre) for vc in vcs]
    return Report(results)


def format_report(report: Report) -> str:
    lines = []
    for i, r in enumerate(report.results, 1):
        vc = r.vc
        if r.status == "valid":
            lines.append(f"[PASS]    VC{i}（{vc.kind}）{vc.description}")
        elif r.status == "invalid":
            ce = ", ".join(f"{k} = {v}" for k, v in r.counterexample.items())
            lines.append(f"[FAIL]    VC{i}（{vc.kind}）{vc.description}")
            lines.append(f"          反例: {ce}")
        else:
            lines.append(f"[UNKNOWN] VC{i}（{vc.kind}）{vc.description}")
            lines.append(f"          原因: {r.reason}")
    lines.append("")
    verdict = {
        "PASS": "结论: PASS —— 所有验证条件恒真，程序满足规约（部分正确性）。",
        "FAIL": "结论: FAIL —— 存在反例，程序不满足规约，拒收。",
        "UNKNOWN": "结论: UNKNOWN —— 求解器无法判定全部验证条件，按门禁策略拒收。",
    }[report.status]
    lines.append(verdict)
    return "\n".join(lines)
