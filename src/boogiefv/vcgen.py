"""最弱前置条件（wp）与验证条件（VC）生成。

只处理部分正确性：证明"若程序终止，则后条件成立"，不证明终止性。
while 必须带不变式 inv，生成两条附加 VC：
  - 保持：inv ∧ 循环条件 ⇒ wp(循环体, inv)
  - 退出：inv ∧ ¬循环条件 ⇒ 后条件
整条 while 语句本身的 wp 结果就是 inv，由外层继续向前传播。

过程调用按契约验证，不展开被调用过程的实现：
  wp(call r := f(a), Q) = Pre_f[a]
      ∧ ∀ 被修改的全局变量', 返回值' ::
          (Post_f[a, 全局'/全局, 返回'/返回] ⇒ Q[全局'/全局, r/返回])
ensures 里的 old(e) 指过程入口时的值：被调用过程自己的 VC 在入口处给这些变量拍快照，
调用方则把 old(e) 换成调用前的 e。

替换是避免变量捕获的；havoc 与调用引入的新名字按"当前公式里还没出现"确定性地选取，
不依赖任何全局计数器，因此同一输入总是得到同一条 VC。
"""
from dataclasses import dataclass

from .ast_nodes import (And, Assert, Assign, Assume, BExpr, BinOp, BoolAssign, BoolLit, BoolVar,
                        Call, Cmp, Havoc, If, Imp, Not, Num, Old, Or, Program, Quantifier,
                        Select, Skip, Store, Var, VarDecl, While, fresh_name, names_bexpr,
                        subst, subst_bool)


@dataclass
class VC:
    kind: str        # entry / preserve / exit
    description: str
    formula: BExpr
    line: int = 0
    decls: dict = None          # 这条 VC 里出现的名字 -> 类型
    precondition: BExpr = None  # 所在过程的前条件，求解器用它精化反例


@dataclass
class Context:
    decls: dict
    procs: dict


def wp_stmts(stmts: list, post: BExpr, vcs: list, ctx: Context) -> BExpr:
    """从后往前计算语句序列的 wp，途中收集循环的附加 VC。"""
    result = post
    for stmt in reversed(stmts):
        result = wp(stmt, result, vcs, ctx)
    return result


def wp(stmt, post: BExpr, vcs: list, ctx: Context) -> BExpr:
    if isinstance(stmt, (Skip, VarDecl)):
        return post
    if isinstance(stmt, Assign):
        return subst(post, stmt.var, stmt.expr)
    if isinstance(stmt, BoolAssign):
        return subst_bool(post, stmt.var, stmt.cond)
    if isinstance(stmt, Havoc):
        fresh = fresh_name(f"{stmt.var}__havoc", names_bexpr(post))
        ctx.decls[fresh] = ctx.decls[stmt.var]
        if ctx.decls[stmt.var] == "bool":
            return subst_bool(post, stmt.var, BoolVar(fresh))
        return subst(post, stmt.var, Var(fresh))
    if isinstance(stmt, Assert):
        return And(stmt.cond, post)
    if isinstance(stmt, Assume):
        return Imp(stmt.cond, post)
    if isinstance(stmt, If):
        then_wp = wp_stmts(stmt.then_body, post, vcs, ctx)
        else_wp = wp_stmts(stmt.else_body, post, vcs, ctx)
        return And(Imp(stmt.cond, then_wp), Imp(Not(stmt.cond), else_wp))
    if isinstance(stmt, While):
        body_wp = wp_stmts(stmt.body, stmt.inv, vcs, ctx)
        vcs.append(VC("preserve", "循环不变式在循环体执行后保持",
                      Imp(And(stmt.inv, stmt.cond), body_wp), stmt.line))
        vcs.append(VC("exit", "退出循环后由不变式推出后续后条件",
                      Imp(And(stmt.inv, Not(stmt.cond)), post), stmt.line))
        return stmt.inv
    if isinstance(stmt, Call):
        return wp_call(stmt, post, ctx)
    raise TypeError(f"未知语句节点: {stmt!r}")


def wp_call(stmt: Call, post: BExpr, ctx: Context) -> BExpr:
    callee = ctx.procs[stmt.name]
    pre, callee_post = callee.requires, callee.ensures
    for (pname, pty), arg in zip(callee.params, stmt.args):
        if pty == "bool":
            pre, callee_post = subst_bool(pre, pname, arg), subst_bool(callee_post, pname, arg)
        else:
            pre, callee_post = subst(pre, pname, arg), subst(callee_post, pname, arg)
    # 调用之后的状态：被修改的全局变量和返回值各取一个新名字
    avoid = names_bexpr(pre) | names_bexpr(callee_post) | names_bexpr(post) | set(ctx.decls)
    fresh = {}
    for g in callee.modifies:
        fresh[g] = fresh_name(f"{g}__call", avoid)
        avoid.add(fresh[g])
        ctx.decls[fresh[g]] = ctx.decls[g]
    for rname, _ in callee.returns:
        fresh[rname] = fresh_name(f"{rname}__ret", avoid)
        avoid.add(fresh[rname])
        ctx.decls[fresh[rname]] = ctx.decls[rname]
    callee_post = _rename(callee_post, fresh)
    targets = {g: fresh[g] for g in callee.modifies}
    targets.update({var: fresh[rname] for var, (rname, _) in zip(stmt.returns, callee.returns)})
    post = _rename(post, targets)
    binders = [(fresh[g], ctx.decls[g]) for g in callee.modifies]
    binders += [(fresh[rname], ctx.decls[rname]) for rname, _ in callee.returns]
    if not binders:
        return And(pre, Imp(callee_post, post))
    return And(pre, Quantifier("forall", binders, Imp(callee_post, post)))


def _rename(b: BExpr, mapping: dict) -> BExpr:
    if isinstance(b, BoolLit):
        return b
    if isinstance(b, BoolVar):
        return BoolVar(mapping.get(b.name, b.name))
    if isinstance(b, Cmp):
        return Cmp(b.op, _rename_expr(b.left, mapping), _rename_expr(b.right, mapping))
    if isinstance(b, (And, Or, Imp)):
        return type(b)(_rename(b.left, mapping), _rename(b.right, mapping))
    if isinstance(b, Not):
        return Not(_rename(b.operand, mapping))
    if isinstance(b, Quantifier):
        bound = {name for name, _ in b.vars}
        return Quantifier(b.kind, b.vars,
                          _rename(b.body, {k: v for k, v in mapping.items() if k not in bound}))
    raise TypeError(f"未知布尔节点: {b!r}")


def _rename_expr(e, mapping: dict):
    if isinstance(e, Num):
        return e
    if isinstance(e, Var):
        return Var(mapping.get(e.name, e.name))
    if isinstance(e, BinOp):
        return BinOp(e.op, _rename_expr(e.left, mapping), _rename_expr(e.right, mapping))
    if isinstance(e, Select):
        return Select(_rename_expr(e.map, mapping), _rename_expr(e.index, mapping))
    if isinstance(e, Store):
        return Store(_rename_expr(e.map, mapping), _rename_expr(e.index, mapping),
                     _rename_expr(e.value, mapping))
    if isinstance(e, Old):
        return _rename_expr(e.expr, {})   # 入口时的值：保持调用前的名字
    raise TypeError(f"未知表达式节点: {e!r}")


def _old_names(b: BExpr) -> set:
    """ensures 里出现在 old(...) 下面的变量名。"""
    out = set()

    def collect(e):
        for node in _expr_nodes(e):
            if isinstance(node, Old):
                out.update(m.name for m in _expr_nodes(node.expr) if isinstance(m, Var))

    def walk(node):
        if isinstance(node, Cmp):
            collect(node.left)
            collect(node.right)
        elif isinstance(node, (And, Or, Imp)):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, Not):
            walk(node.operand)
        elif isinstance(node, Quantifier):
            walk(node.body)

    walk(b)
    return out


def _expr_nodes(e):
    yield e
    if isinstance(e, BinOp):
        yield from _expr_nodes(e.left)
        yield from _expr_nodes(e.right)
    elif isinstance(e, Select):
        yield from _expr_nodes(e.map)
        yield from _expr_nodes(e.index)
    elif isinstance(e, Store):
        yield from _expr_nodes(e.map)
        yield from _expr_nodes(e.index)
        yield from _expr_nodes(e.value)
    elif isinstance(e, Old):
        yield from _expr_nodes(e.expr)


def _replace_old(b: BExpr, snaps: dict) -> BExpr:
    """把 old(e) 换成 e，其中快照过的变量换成入口处的快照变量。"""
    if isinstance(b, BoolLit):
        return b
    if isinstance(b, BoolVar):
        return b
    if isinstance(b, Cmp):
        return Cmp(b.op, _replace_old_expr(b.left, snaps), _replace_old_expr(b.right, snaps))
    if isinstance(b, (And, Or, Imp)):
        return type(b)(_replace_old(b.left, snaps), _replace_old(b.right, snaps))
    if isinstance(b, Not):
        return Not(_replace_old(b.operand, snaps))
    if isinstance(b, Quantifier):
        return Quantifier(b.kind, b.vars, _replace_old(b.body, snaps))
    raise TypeError(f"未知布尔节点: {b!r}")


def _replace_old_expr(e, snaps: dict):
    if isinstance(e, Old):
        return _snap(e.expr, snaps)
    if isinstance(e, BinOp):
        return BinOp(e.op, _replace_old_expr(e.left, snaps), _replace_old_expr(e.right, snaps))
    if isinstance(e, Select):
        return Select(_replace_old_expr(e.map, snaps), _replace_old_expr(e.index, snaps))
    if isinstance(e, Store):
        return Store(_replace_old_expr(e.map, snaps), _replace_old_expr(e.index, snaps),
                     _replace_old_expr(e.value, snaps))
    return e


def _snap(e, snaps: dict):
    if isinstance(e, Num):
        return e
    if isinstance(e, Var):
        return Var(snaps.get(e.name, e.name))
    if isinstance(e, BinOp):
        return BinOp(e.op, _snap(e.left, snaps), _snap(e.right, snaps))
    if isinstance(e, Select):
        return Select(_snap(e.map, snaps), _snap(e.index, snaps))
    if isinstance(e, Store):
        return Store(_snap(e.map, snaps), _snap(e.index, snaps), _snap(e.value, snaps))
    raise TypeError(f"old(...) 里不支持的表达式: {e!r}")


def generate_vcs(program: Program) -> list:
    procs = {p.name: p for p in program.procedures}
    named = len(program.procedures) > 1
    vcs = []
    for proc in program.procedures:
        decls = dict(program.decls)
        ctx = Context(decls, procs)
        ensures, body = proc.ensures, proc.body
        old_names = sorted(_old_names(ensures))
        if old_names:
            # 入口处给 old(...) 用到的变量拍快照：x__pre == x 成立，之后 x 怎么变都不影响快照
            avoid = set(decls) | names_bexpr(ensures)
            snaps, snapshots = {}, []
            for name in old_names:
                snap = fresh_name(f"{name}__pre", avoid)
                avoid.add(snap)
                decls[snap] = decls[name]
                snaps[name] = snap
                snapshots.append(Assume(Cmp("==", Var(name), Var(snap))))
            ensures = _replace_old(ensures, snaps)
            body = snapshots + body
        proc_vcs = []
        main_wp = wp_stmts(body, ensures, proc_vcs, ctx)
        entry_line = next((s.line for s in body if s.line), 0)
        proc_vcs.insert(0, VC("entry", "前条件推出程序的 wp（含最内层不变式入口）",
                              Imp(proc.requires, main_wp), entry_line))
        for vc in proc_vcs:
            vc.decls = decls
            vc.precondition = proc.requires
            if named:
                vc.description = f"[{proc.name}] {vc.description}"
            vcs.append(vc)
    return vcs
