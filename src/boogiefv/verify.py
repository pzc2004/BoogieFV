"""验证流程编排：源码 → 解析 → VC 生成 → 逐条求解 → 总体结论。"""
import hashlib

from .boogie_parser import looks_like_boogie, parse_boogie
from .parser import parse
from .solver import solve_vc
from .vcgen import generate_vcs


class Report:
    def __init__(self, results, spec_version: str):
        self.results = results  # list[VCResult]
        self.spec_version = spec_version

    @property
    def status(self) -> str:
        if any(r.status == "invalid" for r in self.results):
            return "FAIL"
        if any(r.status == "unknown" for r in self.results):
            return "UNKNOWN"
        return "PASS"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "spec_version": self.spec_version,
            "results": [
                {
                    "vc_kind": r.vc.kind,
                    "description": r.vc.description,
                    "line": r.vc.line,
                    "status": r.status,
                    "counterexample": r.counterexample or None,
                    "precondition_satisfied": r.precondition_satisfied,
                    "reason": r.reason or None,
                }
                for r in self.results
            ],
        }


def verify_source(text: str, timeout_ms: int = 10000) -> Report:
    program = parse_boogie(text) if looks_like_boogie(text) else parse(text)
    vcs = generate_vcs(program)
    results = [solve_vc(vc, timeout_ms, refine_with=program.pre, decls=program.decls)
               for vc in vcs]
    spec_version = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    return Report(results, spec_version)


def format_report(report: Report) -> str:
    lines = []
    for i, r in enumerate(report.results, 1):
        vc = r.vc
        location = f"，第 {vc.line} 行" if vc.line else ""
        if r.status == "valid":
            lines.append(f"[PASS]    VC{i}（{vc.kind}{location}）{vc.description}")
        elif r.status == "invalid":
            ce = ", ".join(f"{k} = {v}" for k, v in r.counterexample.items())
            lines.append(f"[FAIL]    VC{i}（{vc.kind}{location}）{vc.description}")
            lines.append(f"          反例: {ce}")
            if r.precondition_satisfied is True:
                lines.append("          反例满足前条件")
            elif r.precondition_satisfied is False:
                lines.append("          反例不满足前条件，可能是不可达状态")
        else:
            lines.append(f"[UNKNOWN] VC{i}（{vc.kind}{location}）{vc.description}")
            lines.append(f"          原因: {r.reason}")
    lines.append("")
    lines.append(f"规约版本: {report.spec_version}")
    verdict = {
        "PASS": "结论: PASS —— 所有验证条件恒真，程序满足规约（部分正确性）。",
        "FAIL": "结论: FAIL —— 存在验证条件未通过；可能是实现错误或循环不变式不足，拒收。",
        "UNKNOWN": "结论: UNKNOWN —— 求解器无法判定全部验证条件，按门禁策略拒收。",
    }[report.status]
    lines.append(verdict)
    return "\n".join(lines)
