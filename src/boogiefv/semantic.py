"""Boogie++ 的声明、作用域与类型检查。

类型：int、bool、bv8 / bv16 / bv32 / bv64、f32（标量），以及键为 int / 位向量、值为
int / 位向量 / f32 的 map 及其嵌套。
bool 变量可以出现在布尔表达式里、可以赋值；不能参与算术，也不能和整数比较。
bv8 / bv16 / bv32 / bv64 是补码整数：算术回绕，比较按有符号数；不支持 div / mod。整数字面量
出现在位向量上下文里按该宽度解释，必须落在它的范围内。
f32 是 IEEE 754 单精度浮点：+ - * / 按就近舍入（roundTiesToEven）计算，可以溢出成无穷或
产生 NaN；比较遇到 NaN 一律为假，== / != 按 IEEE 语义（NaN 不等于自身）。int 与 f32 不能直接
混用，字面量也要写成浮点形式（2.0 而不是 2）；没有 int 与 f32 之间的转换。int 没有 /：
整数除法用 div。isnan(e) / isinf(e) / isfinite(e) 判 NaN 与无穷；samebits(a, b) 判逐位相同
（NaN 与自身逐位相同，所以"没被改过"要用它，而不是 ==）。

一个源文件由全局变量和若干过程组成，最后一个过程是入口。过程之间靠契约调用：
被调用过程只能修改 modifies 子句列出的全局变量，调用方必须同样允许这些变量；
入口过程没有 modifies 子句时视为可以修改任何全局变量。递归过程必须写 decreases（终止度量）。
检查通过后把完整的类型环境写回 program.decls，供求解器生成 SMT 声明。
"""
from .ast_nodes import (And, Assert, Assign, Assume, Barrier, BExpr, BinOp, BitsEq, BoolAssign, BoolLit,
                        BoolVar, Call, Cmp, FloatLit, FloatPred, FuncApp, Havoc, If, Imp, Ite, Not,
                        Num, Old, Or, Program, Quantifier, Select, Skip, Store, Var, VarDecl, While,
                        free_vars, names_expr, split_map_type)
from .parser import ParseError
from .vcgen import recursive_calls

BV_WIDTHS = {"bv8": 8, "bv16": 16, "bv32": 32, "bv64": 64}

# 未解释函数的声明：类型检查时由 check_boogie_program 填好，供 FuncApp 查返回类型。
# 检查是单线程的一次性过程，这里只是省去给每个递归调用多传一个参数。
_FUNCTIONS = {}


def _is_bv(ty: str) -> bool:
    return ty in BV_WIDTHS


def _bv_range(ty: str):
    bits = BV_WIDTHS[ty]
    return -(2 ** (bits - 1)), 2 ** (bits - 1)


def check_boogie_program(program: Program) -> dict:
    for name, ty in program.globals.items():
        _check_type(name, ty)
    for name, decl in program.functions.items():
        for pname, pty in decl.params:
            _check_type(pname, pty)
    _FUNCTIONS.clear()
    _FUNCTIONS.update(program.functions)
    for name, decl in program.functions.items():
        if decl.body is not None:
            _check_function_body(name, decl, program)
    for i, axiom in enumerate(program.axioms, 1):
        _check_bexpr(axiom.formula, {})
    procs = {}
    for proc in program.procedures:
        if proc.name in procs or proc.name in program.globals or proc.name in program.functions:
            raise ParseError(f"过程名重复或与全局变量、函数重名: {proc.name}")
        procs[proc.name] = proc

    decls = dict(program.globals)
    for proc in program.procedures:
        declared = dict(program.globals)
        for name, ty in proc.params + proc.returns:
            if name in declared:
                raise ParseError(f"过程 {proc.name} 的参数 {name} 与已有变量重名")
            _check_type(name, ty)
            declared[name] = ty
        for stmt in proc.body:
            _collect_declarations(stmt, declared)
        _check_bexpr(proc.requires, declared)
        _check_bexpr(proc.ensures, declared, allow_old=True)
        if proc.decreases is not None:
            if _type_of(proc.decreases, declared) != "int":
                raise ParseError("decreases 的表达式必须是 int（终止度量按整数比较大小）")
            extra = names_expr(proc.decreases) - {name for name, _ in proc.params} - set(program.functions)
            if extra:
                raise ParseError(f"过程 {proc.name} 的 decreases 只能引用它的参数，"
                                 f"不能引用 {', '.join(sorted(extra))}")
        for g in proc.modifies:
            if g not in program.globals:
                raise ParseError(f"过程 {proc.name} 的 modifies 引用了不是全局变量的 {g}")
        for stmt in proc.body:
            _check_stmt(stmt, declared, procs)
        for name, ty in declared.items():
            if name in decls and decls[name] != ty:
                raise ParseError(f"变量 {name} 在不同过程里类型不一致：{decls[name]} 与 {ty}")
            decls[name] = ty
    _check_modifies(program, procs)
    for name, callees in recursive_calls(procs).items():
        if callees and procs[name].decreases is None:
            raise ParseError(f"递归过程 {name} 必须写 decreases（终止度量）")
    program.decls = decls
    return decls


def _check_type(name: str, ty: str):
    parts = split_map_type(ty)
    if parts is None:
        if ty not in ("int", "bool", "f32") and not _is_bv(ty):
            raise ParseError(f"变量 {name} 的类型不支持: {ty}")
        return
    key, value = parts
    if key != "int" and not _is_bv(key):
        raise ParseError(f"map {name} 的键类型只支持 int 或位向量，遇到 {key}")
    if split_map_type(value) is None and value not in ("int", "f32") and not _is_bv(value):
        raise ParseError(f"map {name} 的值类型只支持 int、位向量、f32 或嵌套 map，遇到 {value}")
    if split_map_type(value) is not None:
        _check_type(name, value)


def _fits(node, ty: str) -> bool:
    """字面量 node 能否按类型 ty 解释；位向量字面量必须在该宽度的范围内。"""
    if not isinstance(node, Num):
        return False
    if not _is_bv(ty):
        return True
    low, high = _bv_range(ty)
    return low <= node.value < high


def _unify(left: str, right: str, left_node, right_node, what: str) -> str:
    """算术或比较两侧的类型：位向量与整数字面量可以混用，其余必须一致。"""
    if left == right:
        return left
    if {left, right} == {"int", "f32"}:
        raise ParseError("int 与 f32 不能直接混用：整数字面量也要写成浮点形式（2.0 而不是 2）")
    if _is_bv(left) and _fits(right_node, left):
        return left
    if _is_bv(right) and _fits(left_node, right):
        return right
    raise ParseError(f"{what}类型不一致：{left} 与 {right}")


def _collect_declarations(stmt, declared: dict):
    if isinstance(stmt, VarDecl):
        if stmt.name in declared:
            raise ParseError(f"变量重复声明: {stmt.name}")
        _check_type(stmt.name, stmt.type_name)
        declared[stmt.name] = stmt.type_name
    elif isinstance(stmt, If):
        for child in stmt.then_body + stmt.else_body:
            _collect_declarations(child, declared)
    elif isinstance(stmt, While):
        for child in stmt.body:
            _collect_declarations(child, declared)


def _check_stmt(stmt, declared: dict, procs: dict):
    if isinstance(stmt, VarDecl):
        return
    if isinstance(stmt, Assign):
        if stmt.var not in declared:
            raise ParseError(f"使用未声明变量: {stmt.var}")
        target = declared[stmt.var]
        if target == "bool":
            raise ParseError(f"bool 变量 {stmt.var} 只能赋布尔表达式")
        actual = _type_of(stmt.expr, declared)
        if actual != target and not (_is_bv(target) and _fits(stmt.expr, target)):
            raise ParseError(f"赋值类型不匹配：{stmt.var} 是 {target}，右侧是 {actual}")
    elif isinstance(stmt, BoolAssign):
        if stmt.var not in declared:
            raise ParseError(f"使用未声明变量: {stmt.var}")
        if declared[stmt.var] != "bool":
            raise ParseError(f"变量 {stmt.var} 不是 bool，不能赋布尔表达式")
        _check_bexpr(stmt.cond, declared)
    elif isinstance(stmt, Havoc):
        if stmt.var not in declared:
            raise ParseError(f"使用未声明变量: {stmt.var}")
    elif isinstance(stmt, (Assert, Assume)):
        _check_bexpr(stmt.cond, declared)
    elif isinstance(stmt, If):
        _check_bexpr(stmt.cond, declared)
        for child in stmt.then_body + stmt.else_body:
            _check_stmt(child, declared, procs)
    elif isinstance(stmt, While):
        _check_bexpr(stmt.cond, declared)
        _check_bexpr(stmt.inv, declared)
        if stmt.variant is not None and _type_of(stmt.variant, declared) != "int":
            raise ParseError("decreases 的表达式必须是 int（终止度量按整数比较大小）")
        for child in stmt.body:
            _check_stmt(child, declared, procs)
    elif isinstance(stmt, Call):
        callee = procs.get(stmt.name)
        if callee is None:
            raise ParseError(f"调用了未定义的过程 {stmt.name}")
        if len(stmt.args) != len(callee.params):
            raise ParseError(f"过程 {callee.name} 需要 {len(callee.params)} 个参数，调用给了 {len(stmt.args)} 个")
        if len(stmt.returns) != len(callee.returns):
            raise ParseError(f"过程 {callee.name} 返回 {len(callee.returns)} 个值，调用接收 {len(stmt.returns)} 个")
        for arg, (pname, pty) in zip(stmt.args, callee.params):
            if pty == "bool":
                if not isinstance(arg, BExpr):
                    raise ParseError(f"过程 {callee.name} 的参数 {pname} 是 bool，实参不是布尔表达式")
                _check_bexpr(arg, declared)
            else:
                actual = _type_of(arg, declared)
                if actual != pty and not (_is_bv(pty) and _fits(arg, pty)):
                    raise ParseError(f"过程 {callee.name} 的参数 {pname} 是 {pty}，实参是 {actual}")
        for var, (rname, rty) in zip(stmt.returns, callee.returns):
            if var not in declared:
                raise ParseError(f"使用未声明变量: {var}")
            if declared[var] != rty:
                raise ParseError(f"过程 {callee.name} 的返回值 {rname} 是 {rty}，接收它的 {var} 是 {declared[var]}")
    elif isinstance(stmt, (Skip, Barrier)):
        return
    else:
        raise ParseError(f"暂不支持的语句节点: {stmt!r}")


def _type_of(expr, declared: dict, allow_old: bool = False) -> str:
    if isinstance(expr, BExpr):
        raise ParseError("布尔表达式不能出现在算术表达式里")
    if isinstance(expr, Num):
        return "int"
    if isinstance(expr, FloatLit):
        return "f32"
    if isinstance(expr, Ite):
        _check_bexpr(expr.cond, declared, allow_old)
        left = _type_of(expr.then, declared, allow_old)
        right = _type_of(expr.else_, declared, allow_old)
        return _unify(left, right, expr.then, expr.else_, "ite 的两个分支")
    if isinstance(expr, FuncApp):
        decl = _FUNCTIONS.get(expr.name)
        if decl is None:
            raise ParseError(f"调用了未声明的函数 {expr.name}（函数要声明在使用它的过程之前）")
        if len(expr.args) != len(decl.params):
            raise ParseError(f"函数 {expr.name} 需要 {len(decl.params)} 个参数，调用给了 {len(expr.args)} 个")
        for arg, (pname, pty) in zip(expr.args, decl.params):
            actual = _type_of(arg, declared, allow_old)
            if actual != pty and not (_is_bv(pty) and _fits(arg, pty)):
                raise ParseError(f"函数 {expr.name} 的参数 {pname} 是 {pty}，实参是 {actual}")
        return decl.ret
    if isinstance(expr, Old):
        if not allow_old:
            raise ParseError("old(...) 只能出现在 ensures 里")
        return _type_of(expr.expr, declared)
    if isinstance(expr, Var):
        if expr.name not in declared:
            raise ParseError(f"使用未声明变量: {expr.name}")
        ty = declared[expr.name]
        if ty == "bool":
            raise ParseError(f"bool 变量 {expr.name} 不能出现在算术表达式中")
        return ty
    if isinstance(expr, BinOp):
        left = _type_of(expr.left, declared, allow_old)
        right = _type_of(expr.right, declared, allow_old)
        ty = _unify(left, right, expr.left, expr.right, "算术运算的操作数")
        if ty == "f32":
            if expr.op in ("div", "mod"):
                raise ParseError("f32 不支持 div / mod，请用 /")
            return ty
        if expr.op == "/":
            raise ParseError("int 与位向量不支持 /：整数除法请用 div")
        if ty != "int" and not _is_bv(ty):
            raise ParseError("算术运算的操作数必须是 int、位向量或 f32")
        if expr.op in ("div", "mod"):
            divisor = expr.right
            if not (isinstance(divisor, Num) and divisor.value > 0):
                raise ParseError(f"{expr.op} 的除数必须是正整数常量（符号除数会超出线性整数算术）")
            if _is_bv(ty):
                raise ParseError(f"{ty} 不支持 {expr.op}：位向量除法向零取整，与 Boogie 的欧几里得除法不同")
        return ty
    if isinstance(expr, Select):
        ty = _type_of(expr.map, declared, allow_old)
        parts = split_map_type(ty)
        if parts is None:
            raise ParseError(f"对非 map 类型 {ty} 做下标访问")
        if _type_of(expr.index, declared, allow_old) != parts[0] and not _fits(expr.index, parts[0]):
            raise ParseError(f"map 下标类型不匹配：期望 {parts[0]}")
        return parts[1]
    if isinstance(expr, Store):
        ty = _type_of(expr.map, declared, allow_old)
        parts = split_map_type(ty)
        if parts is None:
            raise ParseError(f"对非 map 类型 {ty} 做下标更新")
        if _type_of(expr.index, declared, allow_old) != parts[0] and not _fits(expr.index, parts[0]):
            raise ParseError(f"map 下标类型不匹配：期望 {parts[0]}")
        if _type_of(expr.value, declared, allow_old) != parts[1] and not _fits(expr.value, parts[1]):
            raise ParseError(f"map 更新的值类型不匹配：期望 {parts[1]}")
        return ty
    raise ParseError(f"不支持的表达式节点: {expr!r}")


def _called_functions(node) -> set:
    """表达式或布尔公式里出现的函数名。"""
    out = set()

    def walk(n):
        if isinstance(n, FuncApp):
            out.add(n.name)
            for arg in n.args:
                walk(arg)
        elif isinstance(n, (And, Or, Imp)):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, Not):
            walk(n.operand)
        elif isinstance(n, Quantifier):
            walk(n.body)
        elif isinstance(n, Cmp):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, FloatPred):
            walk(n.expr)
        elif isinstance(n, BitsEq):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, BinOp):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, Select):
            walk(n.map)
            walk(n.index)
        elif isinstance(n, Store):
            walk(n.map)
            walk(n.index)
            walk(n.value)
        elif isinstance(n, Old):
            walk(n.expr)
        elif isinstance(n, Ite):
            walk(n.cond)
            walk(n.then)
            walk(n.else_)

    walk(node)
    return out


def _check_function_body(name, decl, program):
    """函数定义 function f(x: int): T { e }：按宏展开，所以函数体只能引用参数，不能递归。"""
    declared = dict(program.globals)
    declared.update(decl.params)
    params = {pname for pname, _ in decl.params}
    used = free_vars(decl.body) if isinstance(decl.body, BExpr) else names_expr(decl.body)
    extra = used - params
    if extra:
        raise ParseError(f"函数 {name} 的函数体里不能引用参数以外的变量：{', '.join(sorted(extra))}")
    if isinstance(decl.body, BExpr):
        if decl.ret != "bool":
            raise ParseError(f"函数 {name} 的返回类型是 {decl.ret}，函数体却是布尔表达式")
        _check_bexpr(decl.body, declared)
    else:
        ty = _type_of(decl.body, declared)
        if ty != decl.ret and not (_is_bv(decl.ret) and _fits(decl.body, decl.ret)):
            raise ParseError(f"函数 {name} 的返回类型是 {decl.ret}，函数体是 {ty}")
    state = {}

    def visit(fname):
        if state.get(fname) == "done":
            return
        if state.get(fname) == "active":
            raise ParseError(f"函数 {name} 的定义是递归的：函数体按宏展开，不能递归")
        state[fname] = "active"
        for callee in sorted(_called_functions(program.functions[fname].body)):
            if program.functions[callee].body is not None:
                visit(callee)
        state[fname] = "done"

    visit(name)


def _check_bexpr(expr, declared: dict, allow_old: bool = False):
    if isinstance(expr, BoolLit):
        return
    if isinstance(expr, BoolVar):
        if expr.name not in declared:
            raise ParseError(f"使用未声明变量: {expr.name}")
        if declared[expr.name] != "bool":
            raise ParseError(f"变量 {expr.name} 不是 bool，不能当布尔值用")
        return
    if isinstance(expr, FuncApp):
        if _type_of(expr, declared, allow_old) != "bool":
            raise ParseError(f"函数 {expr.name} 的返回类型不是 bool，不能当布尔值用")
        return
    if isinstance(expr, Cmp):
        left = _type_of(expr.left, declared, allow_old)
        right = _type_of(expr.right, declared, allow_old)
        ty = _unify(left, right, expr.left, expr.right, "比较运算的操作数")
        if ty in ("int", "f32") or _is_bv(ty):
            return
        if split_map_type(ty) is not None and expr.op in ("==", "!="):
            return  # map 相等：逐点相等，交给 SMT 的数组外延性
        raise ParseError("比较运算的操作数必须是 int、位向量、f32，或同类型的 map（仅支持 == 和 !=）")
    if isinstance(expr, FloatPred):
        if _type_of(expr.expr, declared, allow_old) != "f32":
            raise ParseError(f"{expr.kind} 的参数必须是 f32")
        return
    if isinstance(expr, BitsEq):
        for side in (expr.left, expr.right):
            if _type_of(side, declared, allow_old) != "f32":
                raise ParseError("samebits 的两个参数都必须是 f32")
        return
    if isinstance(expr, (And, Or, Imp)):
        _check_bexpr(expr.left, declared, allow_old)
        _check_bexpr(expr.right, declared, allow_old)
        return
    if isinstance(expr, Not):
        _check_bexpr(expr.operand, declared, allow_old)
        return
    if isinstance(expr, Quantifier):
        inner = dict(declared)
        bound = set()
        for name, ty in expr.vars:
            _check_type(name, ty)
            if name in declared:
                raise ParseError(f"量词绑定变量 {name} 与已声明变量重名")
            if name in bound:
                raise ParseError(f"量词绑定变量重复: {name}")
            bound.add(name)
            inner[name] = ty
        _check_bexpr(expr.body, inner, allow_old)
        return
    raise ParseError(f"不支持的布尔表达式节点: {expr!r}")


def _written_globals(stmts, procs: dict) -> set:
    """语句序列直接写入的全局变量，以及调用的过程声明会修改的全局变量。"""
    out = set()
    for stmt in stmts:
        if isinstance(stmt, (Assign, BoolAssign, Havoc)):
            out.add(stmt.var)
        elif isinstance(stmt, If):
            out |= _written_globals(stmt.then_body + stmt.else_body, procs)
        elif isinstance(stmt, While):
            out |= _written_globals(stmt.body, procs)
        elif isinstance(stmt, Call):
            out |= set(procs[stmt.name].modifies)
    return out


def _check_modifies(program: Program, procs: dict):
    entry = program.procedures[-1]
    for proc in program.procedures:
        needed = _written_globals(proc.body, procs) & set(program.globals)
        if proc.modifies:
            allowed = set(proc.modifies)
        elif proc is entry:
            allowed = set(program.globals)   # 入口过程不写 modifies 时可以修改任何全局变量
        else:
            allowed = set()
        extra = needed - allowed
        if extra:
            raise ParseError(f"过程 {proc.name} 修改了全局变量 {', '.join(sorted(extra))}，"
                             f"但 modifies 子句没有列出")
