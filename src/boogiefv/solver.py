"""把验证条件翻译成 SMT-LIB，并用 Z3 判定其有效性。

对每条 VC 检查其否定：
  unsat   → VC 恒真，验证通过；
  sat     → 存在反例，返回模型作为反例输入；
  unknown → 求解器无法判定（超时或超出可判定片段），按拒收处理。

自由变量按类型环境声明：int → Int，bvN → 位向量，f32 → (_ FloatingPoint 8 24)，
map → 数组，可嵌套。

f32 按 IEEE 754 单精度精确建模：+ - * / 用 SMT-LIB 的浮点理论、就近舍入（roundTiesToEven），
可以溢出成无穷或产生 NaN；比较遇到 NaN 为假，== 按 IEEE 语义（NaN 不等于自身）。
"""
import re
from fractions import Fraction

import z3

from .ast_nodes import (And, BExpr, BinOp, BitsEq, BoolLit, BoolVar, Cmp, FloatLit, FloatPred,
                      FuncApp, Imp, Ite, Not, Num, Or, Quantifier, Select, Store, Var, free_vars,
                      names_bexpr, names_expr, rename_bound, rename_expr, split_map_type, subst,
                      subst_expr)
from .vcgen import VC

CMP_OP = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "==": "=", "!=": "distinct"}
BV_CMP = {"<": "bvslt", "<=": "bvsle", ">": "bvsgt", ">=": "bvsge", "==": "=", "!=": "distinct"}
BV_BINOP = {"+": "bvadd", "-": "bvsub", "*": "bvmul"}
FP_CMP = {"<": "fp.lt", "<=": "fp.leq", ">": "fp.gt", ">=": "fp.geq", "==": "fp.eq"}
FP_BINOP = {"+": "fp.add", "-": "fp.sub", "*": "fp.mul", "/": "fp.div"}
FLOAT_SORT = "(_ FloatingPoint 8 24)"


def float_smt(text: str, bits: int = None) -> str:
    """f32 字面量的 SMT-LIB 文本：十进制写法按就近舍入取 32 位单精度；给出位模式时按位模式取值。"""
    if bits is not None:
        return f"(fp #b{bits >> 31} #b{(bits >> 23) & 0xff:08b} #b{bits & 0x7fffff:023b})"
    value = Fraction(text)
    magnitude = (f"{value.numerator}.0" if value.denominator == 1
                 else f"(/ {value.numerator}.0 {value.denominator}.0)")
    real = f"(- {magnitude})" if value < 0 else magnitude
    return f"((_ to_fp 8 24) RNE {real})"


def float_text(value) -> str:
    """把 Z3 模型里的 f32 值写成十进制：最短的、能还原出同一个 f32 的写法。"""
    text = str(value).strip()
    if text in ("NaN", "+oo", "-oo"):
        return {"NaN": "NaN", "+oo": "inf", "-oo": "-inf"}[text]
    m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)(?:\*\(2\*\*([+-]?\d+)\))?", text)
    if m:
        number = Fraction(m.group(1)) * (Fraction(2) ** int(m.group(2)) if m.group(2) else 1)
        return repr(float(number))   # 能还原出同一个 f32 的最短十进制
    return text


def smt_sort(ty: str) -> str:
    if ty == "int":
        return "Int"
    if ty == "bool":
        return "Bool"
    if ty.startswith("bv") and ty[2:].isdigit():
        return f"(_ BitVec {ty[2:]})"
    if ty == "f32":
        return FLOAT_SORT
    parts = split_map_type(ty)
    if parts is None:
        raise ValueError(f"未知类型: {ty}")
    return f"(Array {smt_sort(parts[0])} {smt_sort(parts[1])})"


def z3_sort(ty: str, ctx=None):
    if ty == "int":
        return z3.IntSort(ctx=ctx)
    if ty == "bool":
        return z3.BoolSort(ctx=ctx)
    if ty.startswith("bv") and ty[2:].isdigit():
        return z3.BitVecSort(int(ty[2:]), ctx=ctx)
    if ty == "f32":
        return z3.Float32(ctx=ctx)
    key, value = split_map_type(ty)
    return z3.ArraySort(z3_sort(key, ctx), z3_sort(value, ctx))


def _expand(app: FuncApp, funcs: dict):
    """有函数体的函数按宏展开：函数体里的参数换成实参。

    参数先统一改成新名字再代入：直接逐个代入的话，前一个参数的实参里出现后一个参数的名字
    会被再替换一次（f(x, y) { x == y } 用 f(a, b) 展开成 b == b）。
    """
    decl = funcs[app.name]
    body = decl.body
    args = list(app.args)
    used = set()
    for arg in args:
        used |= names_bexpr(arg) if isinstance(arg, BExpr) else names_expr(arg)
    fresh = []
    for k, (pname, _) in enumerate(decl.params):
        name = f"__farg{k}"
        while name in used:
            name += "_"
        used.add(name)
        fresh.append(name)
        body = (rename_bound(body, pname, name) if isinstance(body, BExpr)
                else rename_expr(body, pname, name))
    for name, arg in zip(fresh, args):
        body = subst(body, name, arg) if isinstance(body, BExpr) else subst_expr(body, name, arg)
    return body


def expr_type(e, env: dict, funcs: dict = None) -> str:
    """表达式在类型环境 env 下的类型。整数字面量默认是 int，碰到 bv32 时跟着变成 bv32。"""
    funcs = funcs or {}
    if isinstance(e, Num):
        return "int"
    if isinstance(e, FloatLit):
        return "f32"
    if isinstance(e, Var):
        return env.get(e.name, "int")
    if isinstance(e, BinOp):
        types = (expr_type(e.left, env, funcs), expr_type(e.right, env, funcs))
        return next((t for t in types if t.startswith("bv") or t == "f32"), types[0])
    if isinstance(e, FuncApp):
        return funcs[e.name].ret
    if isinstance(e, Ite):
        return expr_type(e.then, env, funcs)
    if isinstance(e, Select):
        parts = split_map_type(expr_type(e.map, env))
        return parts[1] if parts else "int"
    if isinstance(e, Store):
        return expr_type(e.map, env)
    raise TypeError(f"未知表达式节点: {e!r}")


def expr_smt(e, env: dict = None, expect: str = None, funcs: dict = None) -> str:
    """算术表达式的 SMT-LIB 文本。expect 是上下文要求的类型，用来决定字面量按 int 还是 bv32 写。"""
    env = env or {}
    funcs = funcs or {}
    if isinstance(e, Num):
        if expect and expect.startswith("bv") and expect[2:].isdigit():
            return f"(_ bv{e.value % (1 << int(expect[2:]))} {expect[2:]})"
        return str(e.value) if e.value >= 0 else f"(- {-e.value})"
    if isinstance(e, Var):
        return e.name
    if isinstance(e, FloatLit):
        return float_smt(e.text, e.bits)
    if isinstance(e, BinOp):
        ty = expr_type(e, env, funcs)
        if ty == "f32":
            return (f"({FP_BINOP[e.op]} RNE {expr_smt(e.left, env, ty, funcs)}"
                    f" {expr_smt(e.right, env, ty, funcs)})")
        op = BV_BINOP[e.op] if ty.startswith("bv") else e.op
        return f"({op} {expr_smt(e.left, env, ty, funcs)} {expr_smt(e.right, env, ty, funcs)})"
    if isinstance(e, FuncApp):
        decl = funcs[e.name]
        if decl.body is not None:
            return expr_smt(_expand(e, funcs), env, expect, funcs)
        args = " ".join(expr_smt(arg, env, pty, funcs) for arg, (_, pty) in zip(e.args, decl.params))
        return f"({e.name} {args})"
    if isinstance(e, Ite):
        ty = expr_type(e, env, funcs)
        return (f"(ite {bexpr_smt(e.cond, env, funcs)} {expr_smt(e.then, env, ty, funcs)}"
                f" {expr_smt(e.else_, env, ty, funcs)})")
    if isinstance(e, Select):
        parts = split_map_type(expr_type(e.map, env, funcs))
        key = parts[0] if parts else None
        return f"(select {expr_smt(e.map, env, None, funcs)} {expr_smt(e.index, env, key, funcs)})"
    if isinstance(e, Store):
        parts = split_map_type(expr_type(e.map, env, funcs))
        key, value = parts if parts else (None, None)
        return (f"(store {expr_smt(e.map, env, None, funcs)} {expr_smt(e.index, env, key, funcs)}"
                f" {expr_smt(e.value, env, value, funcs)})")
    raise TypeError(f"未知表达式节点: {e!r}")


def bexpr_smt(b, env: dict = None, funcs: dict = None) -> str:
    env = env or {}
    funcs = funcs or {}
    if isinstance(b, BoolLit):
        return "true" if b.value else "false"
    if isinstance(b, BoolVar):
        return b.name
    if isinstance(b, FuncApp):      # 返回 bool 的函数
        decl = funcs[b.name]
        if decl.body is not None:
            return bexpr_smt(_expand(b, funcs), env, funcs)
        args = " ".join(expr_smt(arg, env, pty, funcs) for arg, (_, pty) in zip(b.args, decl.params))
        return f"({b.name} {args})"
    if isinstance(b, Cmp):
        types = (expr_type(b.left, env, funcs), expr_type(b.right, env, funcs))
        ty = next((t for t in types if t.startswith("bv") or t == "f32"), types[0])
        if ty == "f32":
            left = expr_smt(b.left, env, ty, funcs)
            right = expr_smt(b.right, env, ty, funcs)
            if b.op == "!=":
                return f"(not (fp.eq {left} {right}))"
            return f"({FP_CMP[b.op]} {left} {right})"
        op = (BV_CMP if ty.startswith("bv") else CMP_OP)[b.op]
        return f"({op} {expr_smt(b.left, env, ty, funcs)} {expr_smt(b.right, env, ty, funcs)})"
    if isinstance(b, FloatPred):
        inner = expr_smt(b.expr, env, "f32", funcs)
        if b.kind == "isnan":
            return f"(fp.isNaN {inner})"
        if b.kind == "isinf":
            return f"(fp.isInfinite {inner})"
        return f"(and (not (fp.isNaN {inner})) (not (fp.isInfinite {inner})))"
    if isinstance(b, BitsEq):
        left = expr_smt(b.left, env, "f32", funcs)
        right = expr_smt(b.right, env, "f32", funcs)
        return f"(= ((_ to_ieee_bv) {left}) ((_ to_ieee_bv) {right}))"
    if isinstance(b, And):
        return f"(and {bexpr_smt(b.left, env, funcs)} {bexpr_smt(b.right, env, funcs)})"
    if isinstance(b, Or):
        return f"(or {bexpr_smt(b.left, env, funcs)} {bexpr_smt(b.right, env, funcs)})"
    if isinstance(b, Not):
        return f"(not {bexpr_smt(b.operand, env, funcs)})"
    if isinstance(b, Imp):
        return f"(=> {bexpr_smt(b.left, env, funcs)} {bexpr_smt(b.right, env, funcs)})"
    if isinstance(b, Quantifier):
        binders = " ".join(f"({name} {smt_sort(ty)})" for name, ty in b.vars)
        inner = dict(env)
        inner.update({name: ty for name, ty in b.vars})
        return f"({b.kind} ({binders}) {bexpr_smt(b.body, inner, funcs)})"
    raise TypeError(f"未知布尔节点: {b!r}")


def vc_script(vc: VC, extra=None, decls=None, negate: bool = True) -> str:
    """完整 SMT-LIB 脚本：按类型环境声明自由变量，断言 VC 的否定。
    extra 为可选附加约束（如程序前条件），用于优化反例展示。
    negate=False 时断言公式本身（查可满足性用）。"""
    names = set(free_vars(vc.formula))
    if extra is not None:
        names |= free_vars(extra)
    funcs = vc.functions or {}
    decls_text = "\n".join(
        f"(declare-const {name} {smt_sort((decls or {}).get(name, 'int'))})"
        for name in sorted(names))
    decls_text += "\n" + "\n".join(
        f"(declare-fun {name} ({' '.join(smt_sort(ty) for _, ty in decl.params)})"
        f" {smt_sort(decl.ret)})"
        for name, decl in sorted(funcs.items()))
    env = decls or {}
    text = bexpr_smt(vc.formula, env, funcs)
    script = f"{decls_text}\n(assert {'(not ' + text + ')' if negate else text})\n"
    if extra is not None:
        script += f"(assert {bexpr_smt(extra, env, funcs)})\n"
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


def parse_array_model(text: str, conv=int):
    """把 Z3 打印的数组模型解析成 (默认值, {下标: 值})；认不出来的形式返回 None。

    认得 K(Int, v)、Store(基数组, 下标, 值) 和 [i -> v, ..., else d]。
    conv 把元素值的文本换成 Python 值（int / float 文本）。
    """
    text = text.strip()
    try:
        if text.startswith("K(") and text.endswith(")"):
            _, value = text[2:-1].split(",", 1)
            return conv(value.strip()), {}
        if text.startswith("Store(") and text.endswith(")"):
            inner = text[6:-1]
            parts, depth, start = [], 0, 0
            for i, ch in enumerate(inner):
                if ch in "([":
                    depth += 1
                elif ch in ")]":
                    depth -= 1
                elif ch == "," and depth == 0:
                    parts.append(inner[start:i])
                    start = i + 1
            parts.append(inner[start:])
            if len(parts) != 3:
                return None
            base = parse_array_model(parts[0], conv)
            if base is None:
                return None
            default, entries = base
            entries = dict(entries)
            entries[int(parts[1])] = conv(parts[2].strip())
            return default, entries
        if text.startswith("[") and text.endswith("]"):
            default, entries = None, {}
            for item in text[1:-1].split(","):
                item = item.strip()
                if item.startswith("else "):
                    default = conv(item[5:].strip())
                elif "->" in item:
                    index, value = item.split("->")
                    entries[int(index)] = conv(value.strip())
                else:
                    return None
            return (default, entries) if default is not None else None
    except ValueError:
        return None
    return None


def _extract_model(solver, vc: VC, decls=None) -> dict:
    """标量变量取整数值；map 变量整理成 {"else": 默认值, "下标": 值, ...}。

    嵌套 map 或认不出来的模型形式退回截断的文本。
    """
    model = solver.model()
    ctx = solver.ctx
    counterexample = {}
    for name in sorted(free_vars(vc.formula)):
        ty = (decls or {}).get(name, "int")
        value = model.eval(z3.Const(name, z3_sort(ty, ctx)), model_completion=True)
        if ty == "int":
            counterexample[name] = value.as_long()
            continue
        if ty == "bool":
            counterexample[name] = bool(value)
            continue
        if ty.startswith("bv") and ty[2:].isdigit():
            counterexample[name] = value.as_signed_long()
            continue
        if ty == "f32":
            counterexample[name] = float_text(value)
            continue
        text = str(value)
        parts = split_map_type(ty)
        conv = float_text if parts and parts[1] == "f32" else int
        parsed = parse_array_model(text, conv) if len(text) <= 160 else None
        if parsed is None:
            counterexample[name] = text[:160]
        else:
            default, entries = parsed
            counterexample[name] = {"else": default, **{str(i): v for i, v in sorted(entries.items())}}
    return counterexample


# Z3 的默认求解器（先跑默认策略，判不了再回退到增量求解器）对带量词的公式不可靠：同一条 VC
# 在默认求解器下可能 2 秒后报 "incomplete quantifiers" 或 10 秒超时，交给"先化简再进 smt 核"的
# 策略求解器只要 0.1 秒（two_phase 读错地址、tile_max 的退出 VC 实测）。所以不含浮点的 VC 先用
# 策略求解器，判不了再换默认求解器、别的策略和种子。浮点理论下默认求解器同样时快时慢，含浮点的
# VC 保留原来的顺序：默认求解器优先，判不了再换策略和种子。
# 每一项是 (策略, 随机种子, 是否用完整超时)；None 表示默认求解器。
SIMPLIFY_SMT = ("simplify", "smt")
SOLVE_EQS_SMT = ("simplify", "solve-eqs", "smt")
FP_RETRIES = [(None, 0, True), (SOLVE_EQS_SMT, 0, False), (None, 7, False)]
RETRIES = [(SIMPLIFY_SMT, 0, True), (None, 0, True), (SOLVE_EQS_SMT, 0, False), (None, 7, False)]
RETRY_TIMEOUT_MS = 4000   # 重试时每次最多 4 秒：能解出来的通常 1 秒内就解出来了


def _run(script: str, timeout_ms: int, tactic=None, seed: int = 0):
    # 每条 VC 用独立的 Z3 上下文。Z3 的求解时间与上下文里已有表达式的编号有关：同一条 VC
    # 在攒了几百个表达式的上下文里可能从 0.02 秒变成 10 秒以上（tile_max 的退出 VC 实测），
    # 独立上下文让结论只取决于 VC 本身，不取决于同一进程里之前解过什么。
    ctx = z3.Context()
    solver = (z3.Then(*[z3.Tactic(name, ctx=ctx) for name in tactic]).solver()
              if tactic else z3.Solver(ctx=ctx))
    solver.set("timeout", timeout_ms)
    solver.set("random_seed", seed)
    solver.add(z3.parse_smt2_string(script, ctx=ctx))
    return solver, solver.check()


def check_satisfiable(vc: VC, timeout_ms: int = 10000, decls=None):
    """查一条公式是否可满足：True 可满足，False 不可满足（规约空洞），None 判不了。"""
    script = vc_script(vc, decls=decls, negate=False)
    attempts = FP_RETRIES if FLOAT_SORT in script else RETRIES
    result = z3.unknown
    for tactic, seed, full in attempts:
        limit = timeout_ms if full else min(timeout_ms, RETRY_TIMEOUT_MS)
        _solver, result = _run(script, limit, tactic, seed)
        if result != z3.unknown:
            break
    if result == z3.sat:
        return True
    if result == z3.unsat:
        return False
    return None


def solve_vc(vc: VC, timeout_ms: int = 10000, refine_with=None, decls=None) -> VCResult:
    """refine_with：可选的附加约束（通常是前条件）。
    找到反例后，带上它再解一次，让反例尽量落在满足前条件的输入上；
    附加约束下不可解时保留原反例，并把 precondition_satisfied 标成 False。"""
    script = vc_script(vc, decls=decls)
    attempts = FP_RETRIES if FLOAT_SORT in script else RETRIES
    solver = result = None
    for tactic, seed, full in attempts:
        limit = timeout_ms if full else min(timeout_ms, RETRY_TIMEOUT_MS)
        solver, result = _run(script, limit, tactic, seed)
        if result != z3.unknown:
            break
    if result == z3.unsat:
        return VCResult(vc, "valid")
    if result == z3.sat:
        counterexample = _extract_model(solver, vc, decls)
        precondition_satisfied = None
        if refine_with is not None:
            ctx = z3.Context()
            refined = z3.Solver(ctx=ctx)
            refined.set("timeout", timeout_ms)
            refined.add(z3.parse_smt2_string(vc_script(vc, extra=refine_with, decls=decls), ctx=ctx))
            if refined.check() == z3.sat:
                counterexample = _extract_model(refined, vc, decls)
                precondition_satisfied = True
            else:
                precondition_satisfied = False
        return VCResult(vc, "invalid", counterexample,
                        precondition_satisfied=precondition_satisfied)
    return VCResult(vc, "unknown", reason=solver.reason_unknown())
