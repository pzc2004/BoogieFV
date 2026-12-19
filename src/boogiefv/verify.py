"""验证流程编排：源码 → 解析 → VC 生成 → 逐条求解 → 总体结论。"""
from .boogie_parser import parse_boogie
from .solver import check_satisfiable, solve_vc
from .speclock import SpecLockError, boogie_spec_hash, source_hash
from .vcgen import generate_vcs, vacuity_checks


class Report:
    def __init__(self, results, spec_version: str, source_version: str,
                 spec_locked: bool = False, spec_matches_lock=None, warnings=None):
        self.results = results  # list[VCResult]
        self.warnings = warnings or []    # 规约空洞：[{kind, description, line}]，不影响结论
        self.spec_version = spec_version      # 只覆盖对外规约
        self.source_version = source_version  # 整个源文件
        self.spec_locked = spec_locked
        self.spec_matches_lock = spec_matches_lock

    @property
    def status(self) -> str:
        if any(r.status == "invalid" for r in self.results):
            return "FAIL"
        if any(r.status == "unknown" for r in self.results):
            return "UNKNOWN"
        return "PASS"

    @property
    def unreachable(self) -> list:
        """失败的反例不满足过程前条件的那些 VC：这些状态从前条件出发到不了。"""
        return [r for r in self.results
                if r.status == "invalid" and r.precondition_satisfied is False]

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "unreachable": len(self.unreachable),
            "warnings": self.warnings,
            "spec_version": self.spec_version,
            "source_version": self.source_version,
            "spec_locked": self.spec_locked,
            "spec_matches_lock": self.spec_matches_lock,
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


def verify_source(text: str, timeout_ms: int = 10000, lock: str = None) -> Report:
    """lock 给出时，先核对规约 hash，不一致直接抛 SpecLockError，不做验证。"""
    program = parse_boogie(text)
    spec_version = boogie_spec_hash(program)
    if lock is not None and lock != spec_version:
        raise SpecLockError(f"规约已被修改：lock 记录 {lock}，当前 {spec_version}")
    results = [solve_vc(vc, timeout_ms, refine_with=vc.precondition, decls=vc.decls)
               for vc in generate_vcs(program)]
    warnings = vacuity_warnings(program, timeout_ms)
    return Report(results, spec_version, source_hash(text),
                  spec_locked=lock is not None,
                  spec_matches_lock=True if lock is not None else None, warnings=warnings)


def vacuity_warnings(program, timeout_ms: int = 10000) -> list:
    """规约空洞检查：前条件、循环不变式不可满足的地方。判不了的（unknown）不报。"""
    out = []
    blocked = set()   # 粗一级的检查已经不可满足的循环：细一级的（循环体、退出）不再报
    for check in vacuity_checks(program):
        if check.group in blocked:
            continue
        vc = check.vc
        if check_satisfiable(vc, min(timeout_ms, 2000), decls=vc.decls) is False:
            out.append({"kind": "vacuity", "description": vc.description, "line": vc.line})
            if check.level < 2:
                blocked.add(check.group)
    return out


def _show(value) -> str:
    """反例里的 map：{else 0, [3] = 5}；其余按原样。"""
    if isinstance(value, dict):
        items = [f"else {value['else']}"] if "else" in value else []
        items += [f"[{k}] = {v}" for k, v in value.items() if k != "else"]
        return "{" + ", ".join(items) + "}"
    return str(value)


def format_report(report: Report) -> str:
    lines = []
    for i, r in enumerate(report.results, 1):
        vc = r.vc
        location = f"，第 {vc.line} 行" if vc.line else ""
        if r.status == "valid":
            lines.append(f"[PASS]    VC{i}（{vc.kind}{location}）{vc.description}")
        elif r.status == "invalid":
            ce = ", ".join(f"{k} = {_show(v)}" for k, v in r.counterexample.items())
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
    lines.append(f"源码版本: {report.source_version}")
    if report.spec_locked:
        lines.append("规约锁定: 已锁定，与 lock 文件一致")
    else:
        lines.append("规约锁定: 未锁定（没有 lock 文件）")
    # 写了 decreases 的循环、递归过程同时证明了终止，其余部分仍按部分正确性
    proved = "；写了 decreases 的循环或递归过程同时证明了终止" \
        if any(r.vc.kind in ("variant", "decreases") for r in report.results) else ""
    verdict = {
        "PASS": f"结论: PASS —— 所有验证条件恒真，程序满足规约（部分正确性{proved}）。",
        "FAIL": "结论: FAIL —— 存在验证条件未通过；可能是实现错误或循环不变式不足，拒收。",
        "UNKNOWN": "结论: UNKNOWN —— 求解器无法判定全部验证条件，按门禁策略拒收。",
    }[report.status]
    lines.append(verdict)
    if report.unreachable:
        lines.append(f"其中 {len(report.unreachable)} 条失败的反例不满足过程的前条件"
                     "（从入口到不了这个状态）：应加强循环不变式或前条件，而不是改规约。")
    if report.warnings:
        lines.append("")
        lines.append(f"规约空洞：{len(report.warnings)} 处规约在任何输入下都不成立，"
                     "上面的结论因此是空的（不影响 PASS / FAIL 判定）")
        for warning in report.warnings:
            where = f"，第 {warning['line']} 行" if warning.get("line") else ""
            lines.append(f"  - {warning['description']}{where}")
    return "\n".join(lines)
