"""最弱前置条件（wp）与验证条件（VC）生成。

默认只处理部分正确性：证明"若程序终止，则后条件成立"，不证明终止性。
while 必须带不变式 inv，生成两条附加 VC：
  - 保持：上下文 ∧ inv ∧ 循环条件 ⇒ wp(循环体, inv)
  - 退出：上下文 ∧ inv ∧ ¬循环条件 ⇒ 后条件
整条 while 语句本身的 wp 结果就是 inv，由外层继续向前传播。
"上下文"是到达这个循环时已经成立的式子：外层循环的不变式与循环条件、外层 if 的分支条件。
最外层（且不在分支里）的循环没有上下文，两条 VC 就是 inv ∧ 条件 ⇒ …。
while 后面写了 decreases e，就再加两条 VC 证明终止（见 _variant_vcs）；不写就只证部分正确性。

过程调用按契约验证，不展开被调用过程的实现：
  wp(call r := f(a), Q) = Pre_f[a]
      ∧ ∀ 被修改的全局变量', 返回值' ::
          (Post_f[a, 全局'/全局, 返回'/返回] ⇒ Q[全局'/全局, r/返回])
递归（直接或间接）过程必须写 decreases：递归调用处再加一条 VC——上下文 ∧ 本过程的前条件 ∧
被调用过程的前条件（按实参）⇒ 被调用过程的度量（按实参）< 本过程的度量。
ensures 里的 old(e) 指过程入口时的值：被调用过程自己的 VC 在入口处给这些变量拍快照，
调用方则把 old(e) 换成调用前的 e。

替换是避免变量捕获的；havoc 与调用引入的新名字按"当前公式里还没出现"确定性地选取，
不依赖任何全局计数器，因此同一输入总是得到同一条 VC。
"""
from dataclasses import dataclass, field

from .ast_nodes import (And, Assert, Assign, Assume, Barrier, BExpr, BinOp, BoolAssign, BoolLit, BoolVar,
                        BitsEq, Call, Cmp, FloatLit, FloatPred, FuncApp, Havoc, If, Imp, Ite, Not,
                        Num, Old, Or,
                        Program,
                        Quantifier,
                        Select, Skip, Store, Var, VarDecl, While, free_vars, fresh_name, names_bexpr,
                        names_expr, subst, subst_bool, subst_expr)


@dataclass
class VC:
    kind: str        # entry / preserve / exit / variant
    description: str
    formula: BExpr
    line: int = 0
    decls: dict = None          # 这条 VC 里出现的名字 -> 类型
    precondition: BExpr = None  # 所在过程的前条件，求解器用它精化反例
    functions: dict = None      # 未解释函数：函数名 -> FuncDecl


@dataclass
class Context:
    decls: dict
    procs: dict
    proc: object = None       # 正在生成 VC 的过程
    recursive: dict = None    # 过程名 -> 它里面属于递归（直接或间接）的调用
    ghosts: set = field(default_factory=set)   # 上下文传播时给"旧值"起的新名字（见 _path_after）


def recursive_calls(procs: dict) -> dict:
    """每个过程里属于递归的调用（直接或间接）：{过程名: {被调用过程名}}。"""
    calls = {name: set() for name in procs}
    for name, proc in procs.items():
        stack = list(proc.body)
        while stack:
            stmt = stack.pop()
            if isinstance(stmt, Call):
                calls[name].add(stmt.name)
            elif isinstance(stmt, If):
                stack += stmt.then_body + stmt.else_body
            elif isinstance(stmt, While):
                stack += stmt.body

    def reaches(source, target):
        seen, todo = set(), [source]
        while todo:
            for callee in calls[todo.pop()]:
                if callee not in seen:
                    seen.add(callee)
                    todo.append(callee)
        return target in seen

    return {name: {callee for callee in callees if callee == name or reaches(callee, name)}
            for name, callees in calls.items()}


def _and(*parts):
    """把非 None 的部分按顺序合取起来；只有一个时就是它本身。"""
    out = None
    for part in parts:
        if part is None:
            continue
        out = part if out is None else And(out, part)
    return out


def _modified(stmts: list, procs: dict) -> set:
    """语句表里可能被改动的变量名：赋值、havoc、调用修改的全局变量与接收返回值的变量，嵌套的块也算。"""
    out = set()
    for stmt in stmts:
        if isinstance(stmt, (Assign, BoolAssign, Havoc)):
            out.add(stmt.var)
        elif isinstance(stmt, If):
            out |= _modified(stmt.then_body, procs) | _modified(stmt.else_body, procs)
        elif isinstance(stmt, While):
            out |= _modified(stmt.body, procs)
        elif isinstance(stmt, Call):
            callee = procs.get(stmt.name)
            out |= set(callee.modifies) if callee is not None else set()
            out |= set(stmt.returns)
    return out


def _drop(path: BExpr, names: set) -> BExpr:
    """path 里去掉提到 names 中任何变量的合取项；全都提到了就返回 None。"""
    if path is None or not (free_vars(path) & names):
        return path
    if isinstance(path, And):
        return _and(_drop(path.left, names), _drop(path.right, names))
    return None


def _path_after(stmt, path: BExpr, decls: dict, ghosts: set, procs: dict) -> BExpr:
    """执行完 stmt 之后，path 里还成立的部分，加上 stmt 本身带来的新事实。

    循环 VC 的前提必须是"到达这个循环时"成立的事实。分支条件、外层循环的不变式在分支或
    循环体里的赋值之后就可能不再成立，所以上下文要跟着语句往前推：
      - 赋值：上下文里关于被赋值变量的结论说的是旧值，把旧值改名叫 x__was（一个不冲突的
        新名字），再记下 x == 赋值表达式（其中的 x 同样换成旧值）；
      - havoc、bool 赋值、被调用过程改动的变量：丢掉关于它们的结论；
      - assume / assert：并上自己的条件；
      - 循环之后：并上不变式与循环条件的否定（丢掉循环体里改动过的变量的结论）；
      - if 之后：两个分支推出来的上下文相同就保留，不同就只留没被改动变量的结论。
    """
    if isinstance(stmt, (Skip, VarDecl, Barrier)):
        return path
    if isinstance(stmt, Assign):
        if path is None or stmt.var not in free_vars(path):
            return path
        # 新名字避开程序里声明的名字和上下文里已有的名字。上下文传播自己起的名字（ghosts）
        # 不避开：同一条路径在不同遍里（主遍与 decreases 那一遍）要推出同样的上下文
        old = fresh_name(f"{stmt.var}__was",
                         (set(decls) - ghosts) | names_bexpr(path) | names_expr(stmt.expr))
        decls[old] = decls.get(stmt.var, "int")
        ghosts.add(old)
        return _and(subst(path, stmt.var, Var(old)),
                    Cmp("==", Var(stmt.var), subst_expr(stmt.expr, stmt.var, Var(old))))
    if isinstance(stmt, (BoolAssign, Havoc)):
        return _drop(path, {stmt.var})
    if isinstance(stmt, (Assert, Assume)):
        return _and(path, stmt.cond)
    if isinstance(stmt, If):
        then_path = _path_stmts(stmt.then_body, path, decls, ghosts, procs)
        else_path = _path_stmts(stmt.else_body, path, decls, ghosts, procs)
        if then_path == else_path:
            return then_path
        return _drop(path, _modified(stmt.then_body, procs) | _modified(stmt.else_body, procs))
    if isinstance(stmt, While):
        return _and(_drop(path, _modified(stmt.body, procs)), stmt.inv, Not(stmt.cond))
    if isinstance(stmt, Call):
        callee = procs.get(stmt.name)
        if callee is None:
            return None
        post = callee.ensures
        if post is not None:
            for (pname, pty), arg in zip(callee.params, stmt.args):
                post = subst_bool(post, pname, arg) if pty == "bool" else subst(post, pname, arg)
            for var, (rname, _pty) in zip(stmt.returns, callee.returns):
                post = subst(post, rname, Var(var))
        return _and(_drop(path, set(callee.modifies) | set(stmt.returns)), post)
    return None


def _path_stmts(stmts: list, path: BExpr, decls: dict, ghosts: set, procs: dict) -> BExpr:
    """把上下文推过一整段语句，返回这段语句执行完之后成立的上下文。"""
    for stmt in stmts:
        path = _path_after(stmt, path, decls, ghosts, procs)
    return path


def _paths(stmts: list, path: BExpr, decls: dict, ghosts: set, procs: dict) -> list:
    """这段语句里每条语句开始时成立的上下文（按程序顺序推）。"""
    out = []
    for stmt in stmts:
        out.append(path)
        path = _path_after(stmt, path, decls, ghosts, procs)
    return out


def wp_stmts(stmts: list, post: BExpr, vcs: list, ctx: Context, path: BExpr = None) -> BExpr:
    """从后往前计算语句序列的 wp，途中收集循环的附加 VC。

    path 是这一段语句开始时成立的上下文（外层循环的不变式与条件、外层分支的条件、这段语句里
    之前的 assume），只用作循环 VC 的前提，见 wp 里 While 的说明。每条语句拿到的上下文按
    程序顺序推到了它自己的位置（见 _path_after）。
    """
    if any(isinstance(stmt, (While, If, Call)) for stmt in stmts):
        contexts = _paths(stmts, path, ctx.decls, ctx.ghosts, ctx.procs)
    else:
        contexts = [path] * len(stmts)      # 没有循环、分支、调用：用不到上下文
    result = post
    for stmt, here in zip(reversed(stmts), reversed(contexts)):
        result = wp(stmt, result, vcs, ctx, here)
    return result


def wp(stmt, post: BExpr, vcs: list, ctx: Context, path: BExpr = None) -> BExpr:
    if isinstance(stmt, (Skip, VarDecl, Barrier)):
        return post
    if isinstance(stmt, Assign):
        return subst(post, stmt.var, stmt.expr)
    if isinstance(stmt, BoolAssign):
        return subst_bool(post, stmt.var, stmt.cond)
    if isinstance(stmt, Havoc):
        # 新名字既要避开后继公式里的名字，也要避开已经声明的变量：否则程序里一个恰好叫
        # x__havoc 的变量会被当成 havoc 出来的值，规约就可能被"证明"
        fresh = fresh_name(f"{stmt.var}__havoc", names_bexpr(post) | set(ctx.decls))
        ctx.decls[fresh] = ctx.decls[stmt.var]
        if ctx.decls[stmt.var] == "bool":
            return subst_bool(post, stmt.var, BoolVar(fresh))
        return subst(post, stmt.var, Var(fresh))
    if isinstance(stmt, Assert):
        return And(stmt.cond, post)
    if isinstance(stmt, Assume):
        return Imp(stmt.cond, post)
    if isinstance(stmt, If):
        then_wp = wp_stmts(stmt.then_body, post, vcs, ctx, _and(path, stmt.cond))
        else_wp = wp_stmts(stmt.else_body, post, vcs, ctx, _and(path, Not(stmt.cond)))
        return And(Imp(stmt.cond, then_wp), Imp(Not(stmt.cond), else_wp))
    if isinstance(stmt, While):
        # 循环的 VC 必须对"能到达这个循环的状态"成立：除了自己的不变式与循环条件，
        # 还带着外层的上下文 path；循环体里的循环再把 inv ∧ 条件接到 path 上。
        start = _and(path, And(stmt.inv, stmt.cond))          # 进入循环体时的上下文
        body_wp = wp_stmts(stmt.body, stmt.inv, vcs, ctx, start)
        vcs.append(VC("preserve", "循环不变式在循环体执行后保持",
                      Imp(start, body_wp), stmt.line))
        vcs.append(VC("exit", "退出循环后由不变式推出后续后条件",
                      Imp(_and(path, And(stmt.inv, Not(stmt.cond))), post), stmt.line))
        if stmt.variant is not None:
            _variant_vcs(stmt, vcs, ctx, start)
        return stmt.inv
    if isinstance(stmt, Call):
        return wp_call(stmt, post, vcs, ctx, path)
    raise TypeError(f"未知语句节点: {stmt!r}")


def _variant_vcs(stmt: While, vcs: list, ctx: Context, start: BExpr) -> None:
    """decreases e 的两条 VC：每轮开始时 e >= 0；一轮结束后 e 比这一轮开始时小。

    start 是进入循环体时的上下文（外层上下文 ∧ inv ∧ 循环条件）。
    下降条件按"这一轮开始时的 e"来写：引入新变量 v0，assume v0 == e，再对循环体算
    wp(e < v0)。循环体里嵌着的循环在"下降"这个后条件下的附加 VC 也要收进来：内层循环的
    退出 VC 里后条件出现 v0 的收下（它与主遍里那条后条件不同）；内层循环的保持 VC、它自己
    的 decreases 在这里只是多带一条前提 v0 == e，主遍里已有，不重复收。其中没写 decreases
    的内层循环只按部分正确性处理。
    """
    avoid = set(ctx.decls) | names_bexpr(start) | names_expr(stmt.variant)
    before = fresh_name("__variant", avoid)
    ctx.decls[before] = "int"
    vcs.append(VC("variant", "循环度量非负（decreases）",
                  Imp(start, Cmp(">=", stmt.variant, Num(0))), stmt.line))
    extra = []
    body = [Assume(Cmp("==", Var(before), stmt.variant))] + stmt.body
    decreased = wp_stmts(body, Cmp("<", stmt.variant, Var(before)), extra, ctx, start)
    vcs.append(VC("variant", "循环度量在循环体执行后严格下降（decreases）",
                  Imp(start, decreased), stmt.line))
    for vc in extra:
        if vc.kind == "exit" and before in names_bexpr(vc.formula.right):
            vcs.append(vc)


def wp_call(stmt: Call, post: BExpr, vcs: list, ctx: Context, path: BExpr = None) -> BExpr:
    callee = ctx.procs[stmt.name]
    pre, callee_post = callee.requires, callee.ensures
    for (pname, pty), arg in zip(callee.params, stmt.args):
        if pty == "bool":
            pre, callee_post = subst_bool(pre, pname, arg), subst_bool(callee_post, pname, arg)
        else:
            pre, callee_post = subst(pre, pname, arg), subst(callee_post, pname, arg)
    if ctx.proc is not None and stmt.name in (ctx.recursive or {}).get(ctx.proc.name, ()):
        # 递归调用（直接或间接）：被调用过程的度量按实参算，必须小于本过程的度量。
        # 上下文 path、本过程的前条件与被调用过程的前条件（按实参）成立时要求它。
        measure = callee.decreases
        for (pname, _pty), arg in zip(callee.params, stmt.args):
            measure = subst_expr(measure, pname, arg)
        vcs.append(VC("decreases", f"递归调用 {stmt.name} 的度量严格下降",
                      Imp(_and(path, ctx.proc.requires, pre),
                          Cmp("<", measure, ctx.proc.decreases)), stmt.line))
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
    if isinstance(b, FloatPred):
        return FloatPred(b.kind, _rename_expr(b.expr, mapping))
    if isinstance(b, BitsEq):
        return BitsEq(_rename_expr(b.left, mapping), _rename_expr(b.right, mapping))
    if isinstance(b, (And, Or, Imp)):
        return type(b)(_rename(b.left, mapping), _rename(b.right, mapping))
    if isinstance(b, Not):
        return Not(_rename(b.operand, mapping))
    if isinstance(b, Quantifier):
        bound = {name for name, _ in b.vars}
        return Quantifier(b.kind, b.vars,
                          _rename(b.body, {k: v for k, v in mapping.items() if k not in bound}))
    if isinstance(b, FuncApp):
        return FuncApp(b.name, [_rename_expr(arg, mapping) for arg in b.args])
    raise TypeError(f"未知布尔节点: {b!r}")


def _rename_expr(e, mapping: dict):
    if isinstance(e, (Num, FloatLit)):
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
    if isinstance(e, FuncApp):
        return FuncApp(e.name, [_rename_expr(arg, mapping) for arg in e.args])
    if isinstance(e, Ite):
        return Ite(_rename(e.cond, mapping), _rename_expr(e.then, mapping),
                   _rename_expr(e.else_, mapping))
    raise TypeError(f"未知表达式节点: {e!r}")


def _old_names(b: BExpr) -> set:
    """ensures 里出现在 old(...) 下面的变量名。"""
    out = set()

    def collect(e):
        for node in _expr_nodes(e):
            if isinstance(node, Old):
                out.update(m.name for m in _expr_nodes(node.expr) if isinstance(m, Var))
            elif isinstance(node, Ite):
                walk(node.cond)   # ite 的条件里也可能有 old(...)

    def walk(node):
        if isinstance(node, Cmp):
            collect(node.left)
            collect(node.right)
        elif isinstance(node, FloatPred):
            collect(node.expr)
        elif isinstance(node, BitsEq):
            collect(node.left)
            collect(node.right)
        elif isinstance(node, Ite):
            walk(node.cond)
            collect(node.then)
            collect(node.else_)
        elif isinstance(node, (And, Or, Imp)):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, Not):
            walk(node.operand)
        elif isinstance(node, Quantifier):
            walk(node.body)
        elif isinstance(node, FuncApp):
            collect(node)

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
    elif isinstance(e, FuncApp):
        for arg in e.args:
            yield from _expr_nodes(arg)
    elif isinstance(e, Ite):
        yield from _expr_nodes(e.then)
        yield from _expr_nodes(e.else_)


def _replace_old(b: BExpr, snaps: dict) -> BExpr:
    """把 old(e) 换成 e，其中快照过的变量换成入口处的快照变量。"""
    if isinstance(b, BoolLit):
        return b
    if isinstance(b, BoolVar):
        return b
    if isinstance(b, Cmp):
        return Cmp(b.op, _replace_old_expr(b.left, snaps), _replace_old_expr(b.right, snaps))
    if isinstance(b, FloatPred):
        return FloatPred(b.kind, _replace_old_expr(b.expr, snaps))
    if isinstance(b, BitsEq):
        return BitsEq(_replace_old_expr(b.left, snaps), _replace_old_expr(b.right, snaps))
    if isinstance(b, (And, Or, Imp)):
        return type(b)(_replace_old(b.left, snaps), _replace_old(b.right, snaps))
    if isinstance(b, Not):
        return Not(_replace_old(b.operand, snaps))
    if isinstance(b, Quantifier):
        return Quantifier(b.kind, b.vars, _replace_old(b.body, snaps))
    if isinstance(b, FuncApp):
        return FuncApp(b.name, [_replace_old_expr(arg, snaps) for arg in b.args])
    raise TypeError(f"未知布尔节点: {b!r}")


def _replace_old_expr(e, snaps: dict):
    if isinstance(e, Old):
        return _snap(e.expr, snaps)
    if isinstance(e, BinOp):
        return BinOp(e.op, _replace_old_expr(e.left, snaps), _replace_old_expr(e.right, snaps))
    if isinstance(e, FuncApp):
        return FuncApp(e.name, [_replace_old_expr(arg, snaps) for arg in e.args])
    if isinstance(e, Ite):
        return Ite(_replace_old(e.cond, snaps), _replace_old_expr(e.then, snaps),
                   _replace_old_expr(e.else_, snaps))
    if isinstance(e, Select):
        return Select(_replace_old_expr(e.map, snaps), _replace_old_expr(e.index, snaps))
    if isinstance(e, Store):
        return Store(_replace_old_expr(e.map, snaps), _replace_old_expr(e.index, snaps),
                     _replace_old_expr(e.value, snaps))
    return e


def _snap(e, snaps: dict):
    if isinstance(e, (Num, FloatLit)):
        return e
    if isinstance(e, Var):
        return Var(snaps.get(e.name, e.name))
    if isinstance(e, BinOp):
        return BinOp(e.op, _snap(e.left, snaps), _snap(e.right, snaps))
    if isinstance(e, FuncApp):
        return FuncApp(e.name, [_snap(arg, snaps) for arg in e.args])
    if isinstance(e, Ite):
        return Ite(_replace_old(e.cond, snaps), _snap(e.then, snaps), _snap(e.else_, snaps))
    if isinstance(e, Select):
        return Select(_snap(e.map, snaps), _snap(e.index, snaps))
    if isinstance(e, Store):
        return Store(_snap(e.map, snaps), _snap(e.index, snaps), _snap(e.value, snaps))
    raise TypeError(f"old(...) 里不支持的表达式: {e!r}")


def _distribute(b: BExpr) -> BExpr:
    """把 Imp(c, A ∧ B) 拆成 Imp(c, A) ∧ Imp(c, B)：逻辑上等价，让每条 VC 只管一件事。"""
    if isinstance(b, And):
        return And(_distribute(b.left), _distribute(b.right))
    if isinstance(b, Imp):
        right = _distribute(b.right)
        if isinstance(right, And):
            return And(_distribute(Imp(b.left, right.left)),
                       _distribute(Imp(b.left, right.right)))
        return Imp(b.left, right)
    return b


def _conjuncts(b: BExpr) -> list:
    if isinstance(b, And):
        return _conjuncts(b.left) + _conjuncts(b.right)
    return [b]


_NUM_CMP = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


def _fold(b: BExpr) -> BExpr:
    """常量折叠：wp 里留下的大量 (= 1 1)、true ==> X、true && X 化简掉。"""
    if isinstance(b, BoolLit):
        return b
    if isinstance(b, Not):
        inner = _fold(b.operand)
        return BoolLit(not inner.value) if isinstance(inner, BoolLit) else Not(inner)
    if isinstance(b, And):
        left, right = _fold(b.left), _fold(b.right)
        if isinstance(left, BoolLit):
            return right if left.value else BoolLit(False)
        if isinstance(right, BoolLit):
            return left if right.value else BoolLit(False)
        return And(left, right)
    if isinstance(b, Or):
        left, right = _fold(b.left), _fold(b.right)
        if isinstance(left, BoolLit):
            return BoolLit(True) if left.value else right
        if isinstance(right, BoolLit):
            return BoolLit(True) if right.value else left
        return Or(left, right)
    if isinstance(b, Imp):
        left, right = _fold(b.left), _fold(b.right)
        if isinstance(left, BoolLit):
            return right if left.value else BoolLit(True)
        if isinstance(right, BoolLit):
            return BoolLit(True) if right.value else Not(left)
        return Imp(left, right)
    if isinstance(b, Cmp) and isinstance(b.left, Num) and isinstance(b.right, Num):
        return BoolLit(_NUM_CMP[b.op](b.left.value, b.right.value))   # 只折叠整数字面量
    return b


def split_vc(vc: VC) -> list:
    """把一条 VC 按顶层合取项拆成多条（每条断言、每条后条件各一条）。"""
    parts = [p for p in (_fold(part) for part in _conjuncts(_distribute(_fold(vc.formula))))
             if not (isinstance(p, BoolLit) and p.value)]
    if len(parts) == 1:
        return [VC(vc.kind, vc.description, parts[0], vc.line, vc.decls, vc.precondition)]
    return [VC(vc.kind, f"{vc.description}（分项 {i}/{len(parts)}）", part, vc.line,
               vc.decls, vc.precondition)
            for i, part in enumerate(parts, 1)]


@dataclass
class VacuityCheck:
    """一条规约空洞检查：vc.formula 是要查可满足性的式子。"""
    vc: VC
    group: int       # 同一个循环的检查属于同一组
    level: int       # 0 不变式本身；1 循环可达；2 循环体可达、循环可退出


def vacuity_checks(program: Program) -> list:
    """规约空洞检查：前条件、循环不变式是否可满足。

    验证结论是"若程序终止且不崩，则满足规约"。前条件或循环不变式不可满足时，VC 的前提
    恒假，任何后条件都能"证过"：过程的前条件自相矛盾、循环不变式自相矛盾、循环不可达、
    循环体不可达、循环不会退出（循环之后的后条件是空的）。这些只报出来，不影响 PASS / FAIL。
    同一个循环里粗一级的检查不可满足时（不变式自相矛盾、循环不可达），不再报细一级的。
    """
    axioms = [axiom.formula for axiom in program.axioms]
    procs = {p.name: p for p in program.procedures}
    decls = dict(program.decls)       # 上下文里给旧值起的新名字也记在这里
    ghosts = set()
    out = []
    named = len(program.procedures) > 1
    for proc in program.procedures:
        prefix = f"[{proc.name}] " if named else ""
        if proc.requires is not None:
            out.append(VacuityCheck(VC("vacuity", prefix + "过程的前条件自相矛盾（任何输入都不满足它）",
                                       _and(*axioms, proc.requires), proc.line), -1, 0))
        # 循环的可达性从过程的前条件出发判断：n >= 0 的过程里，if (n < 0) 分支里的循环不可达
        _loop_vacuity(proc.body, _and(*axioms, proc.requires), out, prefix, len(out), decls, ghosts, procs)
    for check in out:
        check.vc.decls = decls
        check.vc.functions = dict(program.functions)
    return out


def _loop_vacuity(stmts: list, path: BExpr, out: list, prefix: str, group: int,
                  decls: dict, ghosts: set, procs: dict) -> None:
    for stmt, path in zip(stmts, _paths(stmts, path, decls, ghosts, procs)):
        if isinstance(stmt, If):
            _loop_vacuity(stmt.then_body, _and(path, stmt.cond), out, prefix, group, decls, ghosts, procs)
            _loop_vacuity(stmt.else_body, _and(path, Not(stmt.cond)), out, prefix, group, decls, ghosts, procs)
        elif isinstance(stmt, While):
            where = f"第 {stmt.line} 行的循环" if stmt.line else "循环"
            group = len(out)
            out.append(VacuityCheck(VC("vacuity", prefix + f"{where}：不变式自相矛盾",
                                       stmt.inv, stmt.line), group, 0))
            out.append(VacuityCheck(VC("vacuity", prefix + f"{where}：循环不可达"
                                       "（不变式与到达它的路径条件矛盾）",
                                       _and(path, stmt.inv), stmt.line), group, 1))
            out.append(VacuityCheck(VC("vacuity", prefix + f"{where}：循环体不可达"
                                       "（不变式与循环条件矛盾）",
                                       _and(path, And(stmt.inv, stmt.cond)), stmt.line), group, 2))
            out.append(VacuityCheck(VC("vacuity", prefix + f"{where}：循环不会退出"
                                       "（不变式与循环条件的否定矛盾），循环之后的后条件是空的",
                                       _and(path, And(stmt.inv, Not(stmt.cond))), stmt.line), group, 2))
            _loop_vacuity(stmt.body, _and(path, And(stmt.inv, stmt.cond)), out, prefix, group, decls, ghosts, procs)


def generate_vcs(program: Program) -> list:
    procs = {p.name: p for p in program.procedures}
    named = len(program.procedures) > 1
    recursive = recursive_calls(procs)
    vcs = []
    for proc in program.procedures:
        decls = dict(program.decls)
        ctx = Context(decls, procs, proc, recursive)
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
        # 公理是每条 VC 的前提：公理 ⇒ VC
        axioms = [axiom.formula for axiom in program.axioms]
        if axioms:
            premises = axioms[0]
            for formula in axioms[1:]:
                premises = And(premises, formula)
            proc_vcs = [VC(vc.kind, vc.description, Imp(premises, vc.formula), vc.line)
                        for vc in proc_vcs]
        # 浮点理论下 Z3 对大公式会超时：含 f32 的过程按合取项拆开，每条断言、每条后条件一条 VC
        if any("f32" in ty for ty in decls.values()):
            proc_vcs = [part for vc in proc_vcs for part in split_vc(vc)]
        for vc in proc_vcs:
            vc.decls = decls
            vc.precondition = proc.requires
            vc.functions = dict(program.functions)
            if named:
                vc.description = f"[{proc.name}] {vc.description}"
            vcs.append(vc)
    return vcs
