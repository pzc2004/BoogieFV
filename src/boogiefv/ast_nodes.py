"""Boogie++ 的 AST 定义：算术表达式、布尔表达式、语句与过程。

表达式：整数常量、变量、+ - * div mod、map 读取 m[i]、map 更新 m[i := v]。
布尔表达式：比较、&& || !、蕴含、true/false、布尔变量、forall/exists 量词。
语句：赋值（int 与 bool）、map 元素赋值（表示为整图赋值）、assert/assume/havoc、var、if、while。
"""
from dataclasses import dataclass, field


class Expr:
    pass


@dataclass
class Num(Expr):
    value: int


@dataclass
class FloatLit(Expr):
    """f32 字面量。text 是源码里的十进制写法；bits 是可选的 IEEE 754 位模式（32 位无符号整数），
    前端给出时按位模式精确取值，避免"十进制 → f64 → f32"的二次舍入。"""
    text: str
    bits: int = None


@dataclass
class Var(Expr):
    name: str


@dataclass
class BinOp(Expr):
    op: str  # '+' | '-' | '*' | 'div' | 'mod'
    left: Expr
    right: Expr


@dataclass
class FuncApp(Expr):
    """未解释函数的应用：f(a, b)。函数的含义由 axiom 给出。"""
    name: str
    args: list


@dataclass
class Ite(Expr):
    """ite(c, a, b)：c 为真时取 a，否则取 b（a、b 同类型）。"""
    cond: "BExpr"   # BExpr 在下面定义
    then: Expr
    else_: Expr


@dataclass
class Old(Expr):
    """old(e)：过程入口时 e 的值。只出现在 ensures 里。"""
    expr: Expr


@dataclass
class Select(Expr):
    """map 读取：m[i]"""
    map: Expr
    index: Expr


@dataclass
class Store(Expr):
    """map 更新：m[i := v]，结果是一个新的 map"""
    map: Expr
    index: Expr
    value: Expr


class BExpr:
    pass


@dataclass
class BoolLit(BExpr):
    value: bool


@dataclass
class BoolVar(BExpr):
    """布尔变量。"""
    name: str


@dataclass
class Cmp(BExpr):
    op: str  # '<' | '<=' | '>' | '>=' | '==' | '!='
    left: Expr
    right: Expr


@dataclass
class FloatPred(BExpr):
    """isnan(e) / isinf(e) / isfinite(e)：e 必须是 f32。"""
    kind: str   # 'isnan' | 'isinf' | 'isfinite'
    expr: Expr


@dataclass
class BitsEq(BExpr):
    """samebits(a, b)：两个 f32 逐位相同。NaN 与自身逐位相同，所以它对 NaN 也自反。"""
    left: Expr
    right: Expr


@dataclass
class And(BExpr):
    left: BExpr
    right: BExpr


@dataclass
class Or(BExpr):
    left: BExpr
    right: BExpr


@dataclass
class Not(BExpr):
    operand: BExpr


@dataclass
class Imp(BExpr):
    left: BExpr
    right: BExpr


@dataclass
class Quantifier(BExpr):
    """forall x: int, y: int :: P 或 exists x: int :: P"""
    kind: str   # 'forall' | 'exists'
    vars: list  # [(name, type_name)]
    body: BExpr


class Stmt:
    pass


@dataclass
class Skip(Stmt):
    line: int = 0


@dataclass
class Barrier(Stmt):
    """barrier;：同步点。验证时不起作用（各段的内存图是过程参数），具体执行时让出，等所有 lane 都到齐。"""
    line: int = 0


@dataclass
class Assign(Stmt):
    var: str
    expr: Expr
    line: int = 0


@dataclass
class BoolAssign(Stmt):
    """给 bool 变量赋值：b := P。"""
    var: str
    cond: BExpr
    line: int = 0


@dataclass
class Call(Stmt):
    """call r1, r2 := f(a, b); 或 call f(a, b);"""
    name: str
    args: list          # 实参表达式
    returns: list       # 接收返回值的变量名
    line: int = 0


@dataclass
class Assert(Stmt):
    cond: BExpr
    line: int = 0


@dataclass
class Assume(Stmt):
    cond: BExpr
    line: int = 0


@dataclass
class Havoc(Stmt):
    var: str
    line: int = 0


@dataclass
class VarDecl(Stmt):
    name: str
    type_name: str
    line: int = 0


@dataclass
class If(Stmt):
    cond: BExpr
    then_body: list
    else_body: list
    line: int = 0


@dataclass
class While(Stmt):
    cond: BExpr
    inv: BExpr
    body: list
    line: int = 0
    variant: Expr = None      # decreases e：可选的终止度量（int 表达式），没有就是只证部分正确性


@dataclass
class Procedure:
    name: str
    params: list = field(default_factory=list)      # [(参数名, 类型)]
    returns: list = field(default_factory=list)     # [(参数名, 类型)]
    requires: BExpr = None
    ensures: BExpr = None
    modifies: list = field(default_factory=list)    # 可能修改的全局变量
    body: list = field(default_factory=list)
    line: int = 0
    decreases: object = None                        # decreases e：递归过程必须写的终止度量（int 表达式）


@dataclass
class FuncDecl:
    """函数的声明：function f(x: int, m: [int]int): int;（未解释函数，含义由 axiom 给出）
    或 function f(x: int): int { x + 1 }（函数定义，按宏展开）。"""
    name: str
    params: list = field(default_factory=list)      # [(参数名, 类型)]
    ret: str = "int"
    body: object = None                             # 函数定义体（Expr 或 BExpr）；None 表示未解释函数


@dataclass
class Axiom:
    """公理：axiom forall x: int :: P;（自由变量必须显式用 forall 绑定）。"""
    formula: BExpr


@dataclass
class Program:
    """一个源文件：全局变量 + 未解释函数与公理 + 若干过程。最后一个过程是入口。"""
    procedures: list = field(default_factory=list)
    globals: dict = field(default_factory=dict)     # 全局变量名 -> 类型
    functions: dict = field(default_factory=dict)   # 函数名 -> FuncDecl
    axioms: list = field(default_factory=list)      # [Axiom]
    decls: dict = field(default_factory=dict)       # 所有名字 -> 类型，由语义检查填充


# ---- 类型字符串工具 ----

def split_map_type(ty: str):
    """'[int]int' -> ('int', 'int')；不是 map 类型时返回 None。"""
    if not ty.startswith("["):
        return None
    depth = 0
    for i, ch in enumerate(ty):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return ty[1:i], ty[i + 1:]
    return None


# ---- 变量名与自由变量 ----

def names_expr(e: Expr) -> set:
    """表达式中出现的全部变量名（表达式不含绑定变量）。"""
    if isinstance(e, (Num, FloatLit)):
        return set()
    if isinstance(e, Var):
        return {e.name}
    if isinstance(e, BinOp):
        return names_expr(e.left) | names_expr(e.right)
    if isinstance(e, Select):
        return names_expr(e.map) | names_expr(e.index)
    if isinstance(e, Store):
        return names_expr(e.map) | names_expr(e.index) | names_expr(e.value)
    if isinstance(e, Old):
        return names_expr(e.expr)
    if isinstance(e, FuncApp):
        out = set()
        for arg in e.args:
            out |= names_expr(arg)
        return out
    if isinstance(e, Ite):
        return free_vars(e.cond) | names_expr(e.then) | names_expr(e.else_)
    raise TypeError(f"未知表达式节点: {e!r}")


def free_vars(b: BExpr) -> set:
    if isinstance(b, BoolLit):
        return set()
    if isinstance(b, BoolVar):
        return {b.name}
    if isinstance(b, Cmp):
        return names_expr(b.left) | names_expr(b.right)
    if isinstance(b, FloatPred):
        return names_expr(b.expr)
    if isinstance(b, BitsEq):
        return names_expr(b.left) | names_expr(b.right)
    if isinstance(b, (And, Or, Imp)):
        return free_vars(b.left) | free_vars(b.right)
    if isinstance(b, Not):
        return free_vars(b.operand)
    if isinstance(b, Quantifier):
        return free_vars(b.body) - {name for name, _ in b.vars}
    if isinstance(b, FuncApp):
        out = set()
        for arg in b.args:
            out |= names_expr(arg)
        return out
    raise TypeError(f"未知布尔节点: {b!r}")


def names_bexpr(b: BExpr) -> set:
    """自由变量与绑定变量全部名字，用于生成不冲突的新名字。"""
    if isinstance(b, Quantifier):
        return free_vars(b) | names_bexpr(b.body) | {name for name, _ in b.vars}
    return free_vars(b)


def fresh_name(base: str, avoid: set) -> str:
    """确定性地取一个不在 avoid 里的新名字，不依赖任何全局状态。"""
    if base not in avoid:
        return base
    i = 1
    while f"{base}_{i}" in avoid:
        i += 1
    return f"{base}_{i}"


# ---- 替换 ----

def subst_expr(e: Expr, var: str, replacement: Expr) -> Expr:
    if isinstance(e, (Num, FloatLit)):
        return e
    if isinstance(e, Var):
        return replacement if e.name == var else e
    if isinstance(e, BinOp):
        return BinOp(e.op, subst_expr(e.left, var, replacement),
                     subst_expr(e.right, var, replacement))
    if isinstance(e, Select):
        return Select(subst_expr(e.map, var, replacement),
                      subst_expr(e.index, var, replacement))
    if isinstance(e, Store):
        return Store(subst_expr(e.map, var, replacement),
                     subst_expr(e.index, var, replacement),
                     subst_expr(e.value, var, replacement))
    if isinstance(e, Old):
        return Old(subst_expr(e.expr, var, replacement))
    if isinstance(e, FuncApp):
        return FuncApp(e.name, [subst_expr(arg, var, replacement) for arg in e.args])
    if isinstance(e, Ite):
        return Ite(subst(e.cond, var, replacement), subst_expr(e.then, var, replacement),
                   subst_expr(e.else_, var, replacement))
    raise TypeError(f"未知表达式节点: {e!r}")


def rename_expr(e: Expr, name: str, fresh: str) -> Expr:
    if isinstance(e, (Num, FloatLit)):
        return e
    if isinstance(e, Var):
        return Var(fresh) if e.name == name else e
    if isinstance(e, BinOp):
        return BinOp(e.op, rename_expr(e.left, name, fresh),
                     rename_expr(e.right, name, fresh))
    if isinstance(e, Select):
        return Select(rename_expr(e.map, name, fresh),
                      rename_expr(e.index, name, fresh))
    if isinstance(e, Store):
        return Store(rename_expr(e.map, name, fresh),
                     rename_expr(e.index, name, fresh),
                     rename_expr(e.value, name, fresh))
    if isinstance(e, Old):
        return Old(rename_expr(e.expr, name, fresh))
    if isinstance(e, FuncApp):
        return FuncApp(e.name, [rename_expr(arg, name, fresh) for arg in e.args])
    if isinstance(e, Ite):
        return Ite(rename_bound(e.cond, name, fresh), rename_expr(e.then, name, fresh),
                   rename_expr(e.else_, name, fresh))
    raise TypeError(f"未知表达式节点: {e!r}")


def rename_bound(b: BExpr, name: str, fresh: str) -> BExpr:
    """把 b 中指向外层绑定变量 name 的出现改名为 fresh；被内层量词重新绑定的跳过。"""
    if isinstance(b, BoolLit):
        return b
    if isinstance(b, BoolVar):
        return BoolVar(fresh) if b.name == name else b
    if isinstance(b, Cmp):
        return Cmp(b.op, rename_expr(b.left, name, fresh),
                   rename_expr(b.right, name, fresh))
    if isinstance(b, FloatPred):
        return FloatPred(b.kind, rename_expr(b.expr, name, fresh))
    if isinstance(b, BitsEq):
        return BitsEq(rename_expr(b.left, name, fresh), rename_expr(b.right, name, fresh))
    if isinstance(b, (And, Or, Imp)):
        return type(b)(rename_bound(b.left, name, fresh),
                       rename_bound(b.right, name, fresh))
    if isinstance(b, Not):
        return Not(rename_bound(b.operand, name, fresh))
    if isinstance(b, Quantifier):
        if any(n == name for n, _ in b.vars):
            return b
        return Quantifier(b.kind, b.vars, rename_bound(b.body, name, fresh))
    if isinstance(b, FuncApp):
        return FuncApp(b.name, [rename_expr(arg, name, fresh) for arg in b.args])
    raise TypeError(f"未知布尔节点: {b!r}")


def _subst_quantifier(b: Quantifier, var: str, fv: set, body_fn) -> Quantifier:
    """代入量词内部：若被代入表达式的自由变量会被量词绑定，先给绑定变量改名。"""
    bound = {name for name, _ in b.vars}
    if var in bound:
        return b  # 被量词绑定，var 在 b 中不是自由变量
    if fv & bound:
        avoid = names_bexpr(b) | fv | {var}
        new_vars = []
        body = b.body
        for name, ty in b.vars:
            if name in fv:
                fresh = fresh_name(name, avoid)
                body = rename_bound(body, name, fresh)
                avoid = avoid | {fresh}
                new_vars.append((fresh, ty))
            else:
                new_vars.append((name, ty))
        return Quantifier(b.kind, new_vars, body_fn(body))
    return Quantifier(b.kind, b.vars, body_fn(b.body))


def subst(b: BExpr, var: str, replacement: Expr) -> BExpr:
    """把 b 中自由出现的 int 变量 var 换成 replacement，必要时给量词改名以避免变量捕获。"""
    if isinstance(b, BoolLit):
        return b
    if isinstance(b, BoolVar):
        return b
    if isinstance(b, Cmp):
        return Cmp(b.op, subst_expr(b.left, var, replacement),
                   subst_expr(b.right, var, replacement))
    if isinstance(b, FloatPred):
        return FloatPred(b.kind, subst_expr(b.expr, var, replacement))
    if isinstance(b, BitsEq):
        return BitsEq(subst_expr(b.left, var, replacement), subst_expr(b.right, var, replacement))
    if isinstance(b, (And, Or, Imp)):
        return type(b)(subst(b.left, var, replacement),
                       subst(b.right, var, replacement))
    if isinstance(b, Not):
        return Not(subst(b.operand, var, replacement))
    if isinstance(b, Quantifier):
        return _subst_quantifier(b, var, names_expr(replacement),
                                 lambda body: subst(body, var, replacement))
    if isinstance(b, FuncApp):
        return FuncApp(b.name, [subst_expr(arg, var, replacement) for arg in b.args])
    raise TypeError(f"未知布尔节点: {b!r}")


def _subst_bool_expr(e: Expr, var: str, cond: BExpr) -> Expr:
    """算术表达式里的 ite 条件可能含 bool 变量：递归代入。"""
    if isinstance(e, (Num, FloatLit, Var)):
        return e
    if isinstance(e, BinOp):
        return BinOp(e.op, _subst_bool_expr(e.left, var, cond), _subst_bool_expr(e.right, var, cond))
    if isinstance(e, Select):
        return Select(_subst_bool_expr(e.map, var, cond), _subst_bool_expr(e.index, var, cond))
    if isinstance(e, Store):
        return Store(_subst_bool_expr(e.map, var, cond), _subst_bool_expr(e.index, var, cond),
                     _subst_bool_expr(e.value, var, cond))
    if isinstance(e, Old):
        return Old(_subst_bool_expr(e.expr, var, cond))
    if isinstance(e, FuncApp):
        return FuncApp(e.name, [_subst_bool_expr(arg, var, cond) for arg in e.args])
    if isinstance(e, Ite):
        return Ite(subst_bool(e.cond, var, cond), _subst_bool_expr(e.then, var, cond),
                   _subst_bool_expr(e.else_, var, cond))
    raise TypeError(f"未知表达式节点: {e!r}")


def subst_bool(b: BExpr, var: str, cond: BExpr) -> BExpr:
    """把 b 中自由出现的 bool 变量 var 换成 cond，必要时给量词改名以避免变量捕获。"""
    if isinstance(b, BoolLit):
        return b
    if isinstance(b, BoolVar):
        return cond if b.name == var else b
    if isinstance(b, Cmp):
        return Cmp(b.op, _subst_bool_expr(b.left, var, cond), _subst_bool_expr(b.right, var, cond))
    if isinstance(b, FloatPred):
        return FloatPred(b.kind, _subst_bool_expr(b.expr, var, cond))
    if isinstance(b, BitsEq):
        return BitsEq(_subst_bool_expr(b.left, var, cond), _subst_bool_expr(b.right, var, cond))
    if isinstance(b, (And, Or, Imp)):
        return type(b)(subst_bool(b.left, var, cond), subst_bool(b.right, var, cond))
    if isinstance(b, Not):
        return Not(subst_bool(b.operand, var, cond))
    if isinstance(b, Quantifier):
        return _subst_quantifier(b, var, free_vars(cond),
                                 lambda body: subst_bool(body, var, cond))
    if isinstance(b, FuncApp):
        return FuncApp(b.name, [_subst_bool_expr(arg, var, cond) for arg in b.args])
    raise TypeError(f"未知布尔节点: {b!r}")


# 兼容旧名字：求解器用它们收集需要声明的自由变量
def vars_expr(e: Expr) -> set:
    return names_expr(e)


def vars_bexpr(b: BExpr) -> set:
    return free_vars(b)
