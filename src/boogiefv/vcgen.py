"""最弱前置条件（wp）与验证条件（VC）生成。

只处理部分正确性：证明"若程序终止，则后条件成立"，不证明终止性。
while 必须带不变式 inv，生成两条附加 VC：
  - 保持：inv ∧ 循环条件 ⇒ wp(循环体, inv)
  - 退出：inv ∧ ¬循环条件 ⇒ 后条件
整条 while 语句本身的 wp 结果就是 inv，由外层继续向前传播。

替换是避免变量捕获的：代入量词内部时，若被代入表达式里的自由变量会被量词绑定，
先给绑定变量改名。havoc 引入的新名字按"当前后继公式里还没出现"确定性地选取，
不依赖任何全局计数器，因此同一输入总是得到同一条 VC。
"""
from dataclasses import dataclass

from .ast_nodes import (And, Assert, Assign, Assume, BExpr, Havoc, If, Imp, Not,
                      Program, Skip, Var, VarDecl, While, fresh_name,
                      names_bexpr, subst)


@dataclass
class VC:
    kind: str        # entry / preserve / exit
    description: str
    formula: BExpr
    line: int = 0


def wp_stmts(stmts: list, post: BExpr, vcs: list) -> BExpr:
    """从后往前计算语句序列的 wp，途中收集循环的附加 VC。"""
    result = post
    for stmt in reversed(stmts):
        result = wp(stmt, result, vcs)
    return result


def wp(stmt, post: BExpr, vcs: list) -> BExpr:
    if isinstance(stmt, (Skip, VarDecl)):
        return post
    if isinstance(stmt, Assign):
        return subst(post, stmt.var, stmt.expr)
    if isinstance(stmt, Havoc):
        fresh = Var(fresh_name(f"{stmt.var}__havoc", names_bexpr(post)))
        return subst(post, stmt.var, fresh)
    if isinstance(stmt, Assert):
        return And(stmt.cond, post)
    if isinstance(stmt, Assume):
        return Imp(stmt.cond, post)
    if isinstance(stmt, If):
        then_wp = wp_stmts(stmt.then_body, post, vcs)
        else_wp = wp_stmts(stmt.else_body, post, vcs)
        return And(Imp(stmt.cond, then_wp), Imp(Not(stmt.cond), else_wp))
    if isinstance(stmt, While):
        body_wp = wp_stmts(stmt.body, stmt.inv, vcs)
        vcs.append(VC("preserve", "循环不变式在循环体执行后保持",
                      Imp(And(stmt.inv, stmt.cond), body_wp), stmt.line))
        vcs.append(VC("exit", "退出循环后由不变式推出后续后条件",
                      Imp(And(stmt.inv, Not(stmt.cond)), post), stmt.line))
        return stmt.inv
    raise TypeError(f"未知语句节点: {stmt!r}")


def generate_vcs(program: Program) -> list:
    vcs: list = []
    main_wp = wp_stmts(program.body, program.post, vcs)
    entry_line = program.body[0].line if program.body else 0
    entry = VC("entry", "前条件推出程序的 wp（含最内层不变式入口）",
               Imp(program.pre, main_wp), entry_line)
    return [entry] + vcs
