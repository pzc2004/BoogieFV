"""Boogie++ 的具体解释器：在给定输入上把过程体真正执行一遍。

验证回答"对所有输入都成立吗"，这里回答"在这组输入上发生了什么"：按语义逐条执行过程体，
收集不成立的断言与规约。Triton 内核的逐 lane 过程配合调度器（schedule.py）可以在
指定的 (pid, lane) 之间交错执行，从而把并发顺序固定下来。

值的表示：int 是 Python int；bool 是 Python bool；f32 是 Fraction（有限值）、math.inf 或 NaN
（见 f32.py）；map 是不可变的 Map（默认值 + 稀疏条目）。

执行是协程式的：每条读内存、每条写内存之前都让出（yield）一次，由调度器决定下一步让哪个
lane 继续；一次执行到底就是普通的具体执行。量词、未解释函数和 havoc 没有具体含义，
遇到时抛 Unsupported，由调用方决定跳过还是报错。
"""

import math
import struct
from dataclasses import dataclass, field
from fractions import Fraction

from .ast_nodes import (And, Assert, Assign, Assume, Barrier, BExpr, BinOp, BitsEq, BoolAssign, BoolLit,
                        BoolVar, Call, Cmp, FloatLit, FloatPred, FuncApp, Havoc, If, Imp, Ite, Not,
                        Num, Old, Or, Quantifier, Select, Skip, Store, Var, VarDecl, While,
                        split_map_type)
from .f32 import _f32, _fadd, _fdiv, _fmul, _is_inf, _is_nan


class Unsupported(Exception):
    """解释器不支持的构造：量词、未解释函数、havoc、除数为 0。"""


class StepLimit(Exception):
    """执行的步数超过上限（循环不终止）。"""


@dataclass(frozen=True, eq=False)
class Map:
    """具体的 map：默认值 + 稀疏条目。不可变，更新时返回新对象。"""
    value_type: str
    default: object
    entries: dict = field(default_factory=dict)

    def get(self, key):
        return self.entries.get(key, self.default)

    def put(self, key, value):
        return Map(self.value_type, self.default, {**self.entries, key: value})

    def __eq__(self, other):
        return (isinstance(other, Map) and self.value_type == other.value_type
                and _same(self.default, other.default) and len(self.entries) == len(other.entries)
                and all(k in other.entries and _same(v, other.entries[k])
                        for k, v in self.entries.items()))

    def __ne__(self, other):
        return not self.__eq__(other)


@dataclass
class Failure:
    """一次不成立的断言或规约。"""
    kind: str          # "precondition" | "assert" | "postcondition"
    line: int
    text: str
    unit: tuple = ()   # 哪个 (pid, lane) 执行时不成立，由调度器填写


@dataclass
class Outcome:
    env: dict                       # 结束时的环境（参数、返回值、局部变量、内存图）
    failures: list = field(default_factory=list)
    unknown: list = field(default_factory=list)   # 解释不了、因而没有检查的规约
    steps: int = 0


def _is_float(v) -> bool:
    return isinstance(v, (float, Fraction))


def _same(a, b) -> bool:
    """逐位相同：NaN 与自身相同（与 Boogie++ 的 samebits 一致）。"""
    return a == b or (_is_nan(a) and _is_nan(b))


def default_value(type_name: str):
    """类型的默认初值：int 0、bool false、f32 0.0、map 是默认值为 0 的空 map。"""
    parts = split_map_type(type_name)
    if parts:
        return Map(parts[1], default_value(parts[1]))
    if type_name == "bool":
        return False
    if type_name == "f32":
        return Fraction(0)
    return 0


def _float_lit(lit: FloatLit):
    """f32 字面量的精确值：有位模式时按位还原，否则十进制文本就近舍入到 f32。"""
    if lit.bits is not None:
        value = struct.unpack("<f", struct.pack("<I", lit.bits))[0]
        return float("nan") if math.isnan(value) else Fraction(value)
    try:
        return _f32(Fraction(lit.text))
    except (ValueError, ZeroDivisionError, OverflowError):
        raise Unsupported(f"无法解析的浮点字面量 {lit.text}")


def _div(a: int, b: int) -> int:
    """欧几里得除法（与 SMT-LIB 的 div 一致）：余数总是非负。"""
    if b == 0:
        raise Unsupported("除数为 0")
    return a // b if a >= 0 else -((-a + b - 1) // b)


def _compare(op: str, a, c) -> bool:
    if isinstance(a, Map) or isinstance(c, Map):
        if op == "==":
            return a == c
        if op == "!=":
            return a != c
        raise Unsupported("map 只能比较相等")
    try:
        # Python 对 NaN 的比较与 IEEE 一致：< <= > >= == 为假，!= 为真
        return {"<": a < c, "<=": a <= c, ">": a > c, ">=": a >= c,
                "==": a == c, "!=": a != c}[op]
    except TypeError:
        raise Unsupported(f"无法比较 {a!r} 与 {c!r}")


# ---- 条件文本（失败信息里用）----

def expr_text(e) -> str:
    if isinstance(e, Num):
        return str(e.value)
    if isinstance(e, FloatLit):
        return e.text
    if isinstance(e, Var):
        return e.name
    if isinstance(e, BinOp):
        return f"({expr_text(e.left)} {e.op} {expr_text(e.right)})"
    if isinstance(e, Select):
        return f"{expr_text(e.map)}[{expr_text(e.index)}]"
    if isinstance(e, Store):
        return f"{expr_text(e.map)}[{expr_text(e.index)} := {expr_text(e.value)}]"
    if isinstance(e, Old):
        return f"old({expr_text(e.expr)})"
    if isinstance(e, FuncApp):
        return f"{e.name}({', '.join(expr_text(a) for a in e.args)})"
    if isinstance(e, Ite):
        return f"ite({bexpr_text(e.cond)}, {expr_text(e.then)}, {expr_text(e.else_)})"
    return repr(e)


def bexpr_text(b) -> str:
    if isinstance(b, BoolLit):
        return "true" if b.value else "false"
    if isinstance(b, BoolVar):
        return b.name
    if isinstance(b, FuncApp):
        return f"{b.name}({', '.join(expr_text(a) for a in b.args)})"
    if isinstance(b, Cmp):
        return f"{expr_text(b.left)} {b.op} {expr_text(b.right)}"
    if isinstance(b, FloatPred):
        return f"{b.kind}({expr_text(b.expr)})"
    if isinstance(b, BitsEq):
        return f"samebits({expr_text(b.left)}, {expr_text(b.right)})"
    if isinstance(b, (And, Or, Imp)):
        op = {And: "&&", Or: "||", Imp: "==>"}[type(b)]
        return f"({bexpr_text(b.left)} {op} {bexpr_text(b.right)})"
    if isinstance(b, Not):
        return f"!({bexpr_text(b.operand)})"
    if isinstance(b, Quantifier):
        bound = ", ".join(f"{n}: {t}" for n, t in b.vars)
        return f"{b.kind} {bound} :: {bexpr_text(b.body)}"
    return repr(b)


class Interpreter:
    """把一个 Boogie++ 程序里的过程在具体输入上执行。

    atomic_lines：这些行上的读内存、写内存不让出。逐 lane 过程里 tl.atomic_add 的
    读-改-写就是这样的两行——它们必须一口气做完，否则重放时会看到本来不会发生的丢更新。
    """

    def __init__(self, program, step_limit: int = 200000, atomic_lines=()):
        self.program = program
        self.procedures = {p.name: p for p in program.procedures}
        self.step_limit = step_limit
        self.atomic_lines = frozenset(atomic_lines)
        self.steps = 0
        self.line = 0        # 当前语句的行号
        self.quiet = False   # 正在检查规约：检查本身不算一次访存，不让出
        self.copies = []     # 这一步里做过的整张内存图的复制：[(目标图, 源图)]

    def run(self, proc, args: dict, requires_env: dict = None) -> Outcome:
        """一次执行到底。requires_env 给出时，前条件在这个环境里检查。"""
        gen = self.run_steps(proc, args, requires_env)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value

    def run_steps(self, proc, args: dict, requires_env: dict = None, env: dict = None):
        """协程：每次让出都停在一条读内存或写内存之前；正常结束时返回 Outcome。

        env 给出时直接用它作为过程的环境（调度器要在两次让出之间同步共享内存）。
        """
        if env is None:
            env = {name: default_value(ty) for name, ty in self.program.globals.items()}
        for name, ty in proc.params:
            if name in env:
                continue
            if name not in args:
                raise ValueError(f"过程 {proc.name} 缺少参数 {name}")
            env[name] = args[name]
        for name, ty in proc.returns:
            env.setdefault(name, default_value(ty))
        old = dict(env)
        outcome = Outcome(env)
        self.quiet = True
        try:
            yield from self._check(proc.requires, requires_env or env, old,
                                   "precondition", proc.line, outcome)
        finally:
            self.quiet = False
        yield from self._block(proc.body, env, old, outcome)
        self.quiet = True
        try:
            yield from self._check(proc.ensures, env, old, "postcondition", proc.line, outcome)
        finally:
            self.quiet = False
        outcome.steps = self.steps
        return outcome

    # ---- 语句 ----

    def _tick(self):
        self.steps += 1
        if self.steps > self.step_limit:
            raise StepLimit(f"执行超过 {self.step_limit} 步")

    def _block(self, stmts, env, old, outcome):
        for s in stmts:
            self._tick()
            self.line = s.line
            yield from self._stmt(s, env, old, outcome)

    def _stmt(self, s, env, old, outcome):
        if isinstance(s, Skip):
            return
        if isinstance(s, Barrier):
            # 同步点：让出，等同一个程序（block）里的 lane 都走到这里再继续（调度器负责）
            yield ("barrier", None, None)
            return
        if isinstance(s, Assign):
            env[s.var] = yield from self._expr(s.expr, env, old)
            if isinstance(s.expr, Var) and isinstance(env.get(s.var), Map):
                # 整张内存图的复制（barrier 之前接上下一段的图；分支、循环结束时并回上一张图）：
                # 记下来，调度器据此知道这个 lane 现在用哪张图
                self.copies.append((s.var, s.expr.name))
            return
        if isinstance(s, BoolAssign):
            env[s.var] = yield from self._bexpr(s.cond, env, old)
            return
        if isinstance(s, VarDecl):
            env[s.name] = default_value(s.type_name)
            return
        if isinstance(s, Assert):
            yield from self._check(s.cond, env, old, "assert", s.line, outcome)
            return
        if isinstance(s, Assume):
            return   # assume 是验证时的建模手段（如求和的展开桥接），具体执行时不起作用
        if isinstance(s, If):
            if (yield from self._bexpr(s.cond, env, old)):
                yield from self._block(s.then_body, env, old, outcome)
            else:
                yield from self._block(s.else_body, env, old, outcome)
            return
        if isinstance(s, While):
            while (yield from self._bexpr(s.cond, env, old)):
                self._tick()
                yield from self._block(s.body, env, old, outcome)
            return
        if isinstance(s, Call):
            yield from self._call(s, env, old, outcome)
            return
        if isinstance(s, Havoc):
            raise Unsupported(f"havoc {s.var} 没有具体取值")
        raise Unsupported(f"无法解释的语句 {s!r}")

    def _call(self, s, env, old, outcome):
        callee = self.procedures.get(s.name)
        if callee is None:
            raise Unsupported(f"调用了没有定义的过程 {s.name}")
        values = []
        for arg in s.args:
            values.append((yield from self._expr(arg, env, old)))
        frame = {name: default_value(ty) for name, ty in self.program.globals.items()}
        frame.update({name: value for (name, _), value in zip(callee.params, values)})
        for name, ty in callee.returns:
            frame.setdefault(name, default_value(ty))
        sub = Outcome(frame)
        # 被调过程的前条件由调用方保证（验证时已经证过），这里不再检查
        yield from self._block(callee.body, frame, dict(frame), sub)
        for name in callee.modifies:
            if name in frame:
                env[name] = frame[name]
        for target, (name, _) in zip(s.returns, callee.returns):
            env[target] = frame[name]
        outcome.failures.extend(sub.failures)
        outcome.unknown.extend(sub.unknown)

    def _check(self, cond, env, old, kind, line, outcome):
        if cond is None:
            return
        try:
            ok = yield from self._bexpr(cond, env, old)
        except Unsupported as e:
            # 前条件是假设：具体执行求不了的部分（量词）按成立处理；断言与后条件求不了才记为未检查
            if kind != "precondition":
                outcome.unknown.append(f"{kind}: {e}")
            return
        if not ok:
            outcome.failures.append(Failure(kind, line, bexpr_text(cond)))

    # ---- 表达式 ----

    def _access(self, kind: str, name, addr):
        """读内存或写内存之前让出。

        事件是 (kind, 图的名字, 地址)：穷举交错（explore.py）靠它判断两次访存是否相关。
        """
        atomic = self.line in self.atomic_lines
        if self.quiet or (atomic and kind == "store"):
            return
        # 原子加的读-改-写不可打断：只在读之前让出一次，事件按"写"报（它确实会写），随后的写不再让出
        yield ("store" if atomic else kind, name, addr)

    def _expr(self, e, env, old):
        if isinstance(e, Num):
            return e.value
        if isinstance(e, FloatLit):
            return _float_lit(e)
        if isinstance(e, Var):
            if e.name not in env:
                raise Unsupported(f"变量 {e.name} 没有取值")
            return env[e.name]
        if isinstance(e, BinOp):
            a = yield from self._expr(e.left, env, old)
            b = yield from self._expr(e.right, env, old)
            return self._binop(e.op, a, b)
        if isinstance(e, Select):
            index = yield from self._expr(e.index, env, old)
            yield from self._access("load", e.map.name if isinstance(e.map, Var) else None, index)
            # 让出之后再取 map：别的 lane 可能刚写过同一个地址
            m = yield from self._expr(e.map, env, old)
            if not isinstance(m, Map):
                raise Unsupported("对非 map 的值取下标")
            return m.get(index)
        if isinstance(e, Store):
            index = yield from self._expr(e.index, env, old)
            value = yield from self._expr(e.value, env, old)
            yield from self._access("store", e.map.name if isinstance(e.map, Var) else None, index)
            m = yield from self._expr(e.map, env, old)
            if not isinstance(m, Map):
                raise Unsupported("对非 map 的值做更新")
            return m.put(index, value)
        if isinstance(e, Old):
            return (yield from self._expr(e.expr, old, old))
        if isinstance(e, Ite):
            branch = e.then if (yield from self._bexpr(e.cond, env, old)) else e.else_
            return (yield from self._expr(branch, env, old))
        if isinstance(e, FuncApp):
            return (yield from self._apply(e, env, old))
        raise Unsupported(f"无法解释的表达式 {e!r}")

    @staticmethod
    def _binop(op: str, a, b):
        if _is_float(a) or _is_float(b):
            if op == "+":
                return _fadd(a, b)
            if op == "-":
                return _fadd(a, -b)
            if op == "*":
                return _fmul(a, b)
            if op == "/":
                return _fdiv(a, b)
            raise Unsupported(f"浮点数不支持 {op}")
        if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, Map) or isinstance(b, Map):
            raise Unsupported(f"算术运算 {op} 的操作数类型不对")
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "div":
            return _div(a, b)
        if op == "mod":
            return a - b * _div(a, b)
        raise Unsupported(f"未知的运算符 {op}")

    def _apply(self, app, env, old):
        """函数应用：有函数体的按定义求值，未解释函数没有具体含义。"""
        decl = self.program.functions.get(app.name)
        if decl is None or decl.body is None:
            raise Unsupported(f"未解释函数 {app.name}")
        frame = dict(env)
        for (pname, _), arg in zip(decl.params, app.args):
            frame[pname] = yield from self._expr(arg, env, old)
        if isinstance(decl.body, BExpr):
            return (yield from self._bexpr(decl.body, frame, old))
        return (yield from self._expr(decl.body, frame, old))

    def _bexpr(self, b, env, old):
        if isinstance(b, BoolLit):
            return b.value
        if isinstance(b, BoolVar):
            value = env.get(b.name)
            if not isinstance(value, bool):
                raise Unsupported(f"布尔变量 {b.name} 没有取值")
            return value
        if isinstance(b, FuncApp):
            return (yield from self._apply(b, env, old))
        if isinstance(b, Cmp):
            a = yield from self._expr(b.left, env, old)
            c = yield from self._expr(b.right, env, old)
            return _compare(b.op, a, c)
        if isinstance(b, FloatPred):
            v = yield from self._expr(b.expr, env, old)
            if b.kind == "isnan":
                return _is_nan(v)
            if b.kind == "isinf":
                return _is_inf(v)
            return not _is_nan(v) and not _is_inf(v)
        if isinstance(b, BitsEq):
            a = yield from self._expr(b.left, env, old)
            c = yield from self._expr(b.right, env, old)
            return _same(a, c)
        if isinstance(b, And):
            if not (yield from self._bexpr(b.left, env, old)):
                return False
            return (yield from self._bexpr(b.right, env, old))
        if isinstance(b, Or):
            if (yield from self._bexpr(b.left, env, old)):
                return True
            return (yield from self._bexpr(b.right, env, old))
        if isinstance(b, Imp):
            if not (yield from self._bexpr(b.left, env, old)):
                return True
            return (yield from self._bexpr(b.right, env, old))
        if isinstance(b, Not):
            return not (yield from self._bexpr(b.operand, env, old))
        if isinstance(b, Quantifier):
            return (yield from self._quantifier(b, env, old))
        raise Unsupported(f"无法解释的布尔表达式 {b!r}")

    QUANTIFIER_LIMIT = 100000

    def _quantifier(self, b, env, old):
        """有界量词逐个求值：forall i: int :: lo <= i && i < hi ==> P 与
        exists i: int :: lo <= i && i < hi && P。

        多个绑定变量、界不是具体整数、范围太大或不是这种形状的量词解释不了（Unsupported）。
        """
        if len(b.vars) != 1 or b.vars[0][1] != "int":
            raise Unsupported("量词")
        name = b.vars[0][0]
        if b.kind == "forall" and isinstance(b.body, Imp):
            guard, inner = b.body.left, b.body.right
        elif b.kind == "exists" and isinstance(b.body, And):
            guard, inner = b.body.left, b.body.right
        else:
            raise Unsupported("量词")
        if not (isinstance(guard, And) and isinstance(guard.left, Cmp) and isinstance(guard.right, Cmp)
                and guard.left.op == "<=" and guard.right.op == "<"
                and isinstance(guard.left.right, Var) and guard.left.right.name == name
                and isinstance(guard.right.left, Var) and guard.right.left.name == name):
            raise Unsupported("量词")
        lo = yield from self._expr(guard.left.left, env, old)
        hi = yield from self._expr(guard.right.right, env, old)
        if not (isinstance(lo, int) and isinstance(hi, int)) or hi - lo > self.QUANTIFIER_LIMIT:
            raise Unsupported("量词")
        saved = env.get(name)
        try:
            for value in range(lo, hi):
                env[name] = value
                result = yield from self._bexpr(inner, env, old)
                if result != (b.kind == "forall"):
                    return result
        finally:
            if saved is None:
                env.pop(name, None)
            else:
                env[name] = saved
        return b.kind == "forall"


def run_text(text: str, args: dict, proc: str = None, step_limit: int = 200000) -> Outcome:
    """解析一段 Boogie++ 并执行其中的过程（proc 缺省是最后一个过程）。"""
    from .boogie_parser import parse_boogie
    program = parse_boogie(text)
    target = program.procedures[-1] if proc is None else \
        next(p for p in program.procedures if p.name == proc)
    return Interpreter(program, step_limit).run(target, args)
