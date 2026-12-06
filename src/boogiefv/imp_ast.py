"""IMP 语言与规约标注的 AST 定义。"""
from dataclasses import dataclass


class Expr:
    pass


@dataclass
class Num(Expr):
    value: int


@dataclass
class Var(Expr):
    name: str


@dataclass
class BinOp(Expr):
    op: str  # '+' | '-' | '*'
    left: Expr
    right: Expr


class BExpr:
    pass


@dataclass
class BoolLit(BExpr):
    value: bool


@dataclass
class Cmp(BExpr):
    op: str  # '<' | '<=' | '>' | '>=' | '==' | '!='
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


class Stmt:
    pass


@dataclass
class Skip(Stmt):
    line: int = 0


@dataclass
class Assign(Stmt):
    var: str
    expr: Expr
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


@dataclass
class Program:
    pre: BExpr
    body: list
    post: BExpr


def subst_expr(e: Expr, var: str, replacement: Expr) -> Expr:
    if isinstance(e, Num):
        return e
    if isinstance(e, Var):
        return replacement if e.name == var else e
    if isinstance(e, BinOp):
        return BinOp(e.op, subst_expr(e.left, var, replacement),
                     subst_expr(e.right, var, replacement))
    raise TypeError(f"未知表达式节点: {e!r}")


def subst(b: BExpr, var: str, replacement: Expr) -> BExpr:
    if isinstance(b, BoolLit):
        return b
    if isinstance(b, Cmp):
        return Cmp(b.op, subst_expr(b.left, var, replacement),
                   subst_expr(b.right, var, replacement))
    if isinstance(b, And):
        return And(subst(b.left, var, replacement), subst(b.right, var, replacement))
    if isinstance(b, Or):
        return Or(subst(b.left, var, replacement), subst(b.right, var, replacement))
    if isinstance(b, Not):
        return Not(subst(b.operand, var, replacement))
    if isinstance(b, Imp):
        return Imp(subst(b.left, var, replacement), subst(b.right, var, replacement))
    raise TypeError(f"未知布尔节点: {b!r}")


def vars_expr(e: Expr) -> set:
    if isinstance(e, Num):
        return set()
    if isinstance(e, Var):
        return {e.name}
    if isinstance(e, BinOp):
        return vars_expr(e.left) | vars_expr(e.right)
    raise TypeError(f"未知表达式节点: {e!r}")


def vars_bexpr(b: BExpr) -> set:
    if isinstance(b, BoolLit):
        return set()
    if isinstance(b, Cmp):
        return vars_expr(b.left) | vars_expr(b.right)
    if isinstance(b, (And, Or, Imp)):
        return vars_bexpr(b.left) | vars_bexpr(b.right)
    if isinstance(b, Not):
        return vars_bexpr(b.operand)
    raise TypeError(f"未知布尔节点: {b!r}")
