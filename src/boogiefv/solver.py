"""把验证条件翻译成 SMT-LIB，并用 Z3 判定其有效性。

对每条 VC 检查其否定：
  unsat   → VC 恒真，验证通过；
  sat     → 存在反例，返回模型作为反例输入；
  unknown → 求解器无法判定（超时或超出可判定片段），按拒收处理。
"""
import z3

from .imp_ast import (And, BinOp, BoolLit, Cmp, Imp, Not, Num, Or, Var,
                      vars_bexpr)
from .vcgen import VC

CMP_OP = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "==": "=", "!=": "distinct"}


def expr_smt(e) -> str:
    if isinstance(e, Num):
        return str(e.value) if e.value >= 0 else f"(- {-e.value})"
    if isinstance(e, Var):
        return e.name
    if isinstance(e, BinOp):
        return f"({e.op} {expr_smt(e.left)} {expr_smt(e.right)})"
    raise TypeError(f"未知表达式节点: {e!r}")


def bexpr_smt(b) -> str:
    if isinstance(b, BoolLit):
        return "true" if b.value else "false"
    if isinstance(b, Cmp):
        return f"({CMP_OP[b.op]} {expr_smt(b.left)} {expr_smt(b.right)})"
    if isinstance(b, And):
        return f"(and {bexpr_smt(b.left)} {bexpr_smt(b.right)})"
    if isinstance(b, Or):
        return f"(or {bexpr_smt(b.left)} {bexpr_smt(b.right)})"
    if isinstance(b, Not):
        return f"(not {bexpr_smt(b.operand)})"
    if isinstance(b, Imp):
        return f"(=> {bexpr_smt(b.left)} {bexpr_smt(b.right)})"
    raise TypeError(f"未知布尔节点: {b!r}")


def vc_script(vc: VC, extra=None) -> str:
    """完整 SMT-LIB 脚本：声明自由变量为整数常量，断言 VC 的否定。
    extra 为可选附加约束（如程序前条件），用于优化反例展示。"""
    decls = "\n".join(f"(declare-const {name} Int)"
                      for name in sorted(vars_bexpr(vc.formula)))
    script = f"{decls}\n(assert (not {bexpr_smt(vc.formula)}))\n"
    if extra is not None:
        script += f"(assert {bexpr_smt(extra)})\n"
    return script


class VCResult:
    def __init__(self, vc: VC, status: str, counterexample: dict = None,
                 reason: str = "", precondition_satisfied=None):
        self.vc = vc
        self.status = status  # "valid" | "invalid" | "unknown"
        self.counterexample = counterexample or {}
        self.reason = reason
        self.precondition_satisfied = precondition_satisfied

    def __repr__(self):
        return f"VCResult({self.vc.kind}, {self.status}, {self.counterexample}, {self.reason})"


def _extract_model(solver, vc: VC) -> dict:
    model = solver.model()
    counterexample = {}
    for name in sorted(vars_bexpr(vc.formula)):
        value = model.eval(z3.Int(name), model_completion=True)
        counterexample[name] = value.as_long()
    return counterexample


def solve_vc(vc: VC, timeout_ms: int = 10000, refine_with=None) -> VCResult:
    """refine_with：可选的附加约束（通常是前条件）。
    找到反例后，带上它再解一次，让反例尽量落在满足前条件的输入上，
    便于阅读；附加约束下不可解时仍返回原始反例。"""
    script = vc_script(vc)
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(z3.parse_smt2_string(script))
    result = solver.check()
    if result == z3.unsat:
        return VCResult(vc, "valid")
    if result == z3.sat:
        counterexample = _extract_model(solver, vc)
        precondition_satisfied = None
        if refine_with is not None:
            refined = z3.Solver()
            refined.set("timeout", timeout_ms)
            refined.add(z3.parse_smt2_string(vc_script(vc, extra=refine_with)))
            if refined.check() == z3.sat:
                counterexample = _extract_model(refined, vc)
                precondition_satisfied = True
            else:
                precondition_satisfied = False
        return VCResult(vc, "invalid", counterexample,
                        precondition_satisfied=precondition_satisfied)
    return VCResult(vc, "unknown", reason=solver.reason_unknown())
