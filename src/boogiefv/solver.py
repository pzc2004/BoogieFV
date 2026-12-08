"""把验证条件翻译成 SMT-LIB，并用 Z3 判定其有效性。

对每条 VC 检查其否定：
  unsat   → VC 恒真，验证通过；
  sat     → 存在反例，返回模型作为反例输入；
  unknown → 求解器无法判定（超时或超出可判定片段），按拒收处理。

自由变量按类型环境声明：int → Int，map → (Array Int Int)，可嵌套。
"""
import z3

from .ast_nodes import (And, BinOp, BoolLit, Cmp, Imp, Not, Num, Or, Quantifier,
                      Select, Store, Var, free_vars, split_map_type)
from .vcgen import VC

CMP_OP = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "==": "=", "!=": "distinct"}


def smt_sort(ty: str) -> str:
    if ty == "int":
        return "Int"
    if ty == "bool":
        return "Bool"
    parts = split_map_type(ty)
    if parts is None:
        raise ValueError(f"未知类型: {ty}")
    return f"(Array {smt_sort(parts[0])} {smt_sort(parts[1])})"


def z3_sort(ty: str):
    if ty == "int":
        return z3.IntSort()
    if ty == "bool":
        return z3.BoolSort()
    key, value = split_map_type(ty)
    return z3.ArraySort(z3_sort(key), z3_sort(value))


def expr_smt(e) -> str:
    if isinstance(e, Num):
        return str(e.value) if e.value >= 0 else f"(- {-e.value})"
    if isinstance(e, Var):
        return e.name
    if isinstance(e, BinOp):
        return f"({e.op} {expr_smt(e.left)} {expr_smt(e.right)})"
    if isinstance(e, Select):
        return f"(select {expr_smt(e.map)} {expr_smt(e.index)})"
    if isinstance(e, Store):
        return f"(store {expr_smt(e.map)} {expr_smt(e.index)} {expr_smt(e.value)})"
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
    if isinstance(b, Quantifier):
        binders = " ".join(f"({name} {smt_sort(ty)})" for name, ty in b.vars)
        return f"({b.kind} ({binders}) {bexpr_smt(b.body)})"
    raise TypeError(f"未知布尔节点: {b!r}")


def vc_script(vc: VC, extra=None, decls=None) -> str:
    """完整 SMT-LIB 脚本：按类型环境声明自由变量，断言 VC 的否定。
    extra 为可选附加约束（如程序前条件），用于优化反例展示。"""
    names = set(free_vars(vc.formula))
    if extra is not None:
        names |= free_vars(extra)
    decls_text = "\n".join(
        f"(declare-const {name} {smt_sort((decls or {}).get(name, 'int'))})"
        for name in sorted(names))
    script = f"{decls_text}\n(assert (not {bexpr_smt(vc.formula)}))\n"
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


def _extract_model(solver, vc: VC, decls=None) -> dict:
    """标量变量取整数值；map 变量给出模型的文本形式（截断），不做展开。"""
    model = solver.model()
    counterexample = {}
    for name in sorted(free_vars(vc.formula)):
        ty = (decls or {}).get(name, "int")
        value = model.eval(z3.Const(name, z3_sort(ty)), model_completion=True)
        counterexample[name] = value.as_long() if ty == "int" else str(value)[:160]
    return counterexample


def solve_vc(vc: VC, timeout_ms: int = 10000, refine_with=None, decls=None) -> VCResult:
    """refine_with：可选的附加约束（通常是前条件）。
    找到反例后，带上它再解一次，让反例尽量落在满足前条件的输入上；
    附加约束下不可解时保留原反例，并把 precondition_satisfied 标成 False。"""
    script = vc_script(vc, decls=decls)
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(z3.parse_smt2_string(script))
    result = solver.check()
    if result == z3.unsat:
        return VCResult(vc, "valid")
    if result == z3.sat:
        counterexample = _extract_model(solver, vc, decls)
        precondition_satisfied = None
        if refine_with is not None:
            refined = z3.Solver()
            refined.set("timeout", timeout_ms)
            refined.add(z3.parse_smt2_string(vc_script(vc, extra=refine_with, decls=decls)))
            if refined.check() == z3.sat:
                counterexample = _extract_model(refined, vc, decls)
                precondition_satisfied = True
            else:
                precondition_satisfied = False
        return VCResult(vc, "invalid", counterexample,
                        precondition_satisfied=precondition_satisfied)
    return VCResult(vc, "unknown", reason=solver.reason_unknown())
