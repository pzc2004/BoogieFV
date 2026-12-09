"""Boogie 核心子集的声明、作用域与类型检查。

类型：int、bool、bv32（标量），以及键为 int / bv32、值为 int / bv32 的 map 及其嵌套。
bool 变量可以出现在布尔表达式里、可以赋值；不能参与算术，也不能和整数比较。
bv32 是 32 位补码整数：算术回绕，比较按有符号数；不支持 div / mod。整数字面量出现在 bv32
上下文里按 bv32 解释，必须落在 int32 范围内。
检查通过后把完整的类型环境写回 program.decls，供求解器生成 SMT 声明。
"""
from .ast_nodes import (And, Assert, Assign, Assume, BExpr, BinOp, BoolAssign, BoolLit,
                      BoolVar, Cmp, Havoc, If, Imp, Not, Num, Or, Program, Quantifier,
                      Select, Skip, Store, Var, VarDecl, While, split_map_type)
from .parser import ParseError


def check_boogie_program(program: Program, declarations: dict) -> dict:
    declared = dict(declarations)
    for name, ty in declared.items():
        _check_type(name, ty)
    for stmt in program.body:
        _collect_declarations(stmt, declared)
    _check_bexpr(program.pre, declared)
    _check_bexpr(program.post, declared)
    for stmt in program.body:
        _check_stmt(stmt, declared)
    program.decls = declared
    return declared


BV32_MIN, BV32_MAX = -(2 ** 31), 2 ** 31


def _check_type(name: str, ty: str):
    parts = split_map_type(ty)
    if parts is None:
        if ty not in ("int", "bool", "bv32"):
            raise ParseError(f"变量 {name} 的类型不支持: {ty}")
        return
    key, value = parts
    if key not in ("int", "bv32"):
        raise ParseError(f"map {name} 的键类型只支持 int / bv32，遇到 {key}")
    if split_map_type(value) is None and value not in ("int", "bv32"):
        raise ParseError(f"map {name} 的值类型只支持 int / bv32 或嵌套 map，遇到 {value}")
    if split_map_type(value) is not None:
        _check_type(name, value)


def _fits(node, ty: str) -> bool:
    """字面量 node 能否按类型 ty 解释；bv32 字面量必须在 int32 范围内。"""
    if not isinstance(node, Num):
        return False
    return ty != "bv32" or BV32_MIN <= node.value < BV32_MAX


def _unify(left: str, right: str, left_node, right_node, what: str) -> str:
    """算术或比较两侧的类型：bv32 与整数字面量可以混用，其余必须一致。"""
    if left == right:
        return left
    if left == "bv32" and _fits(right_node, "bv32"):
        return "bv32"
    if right == "bv32" and _fits(left_node, "bv32"):
        return "bv32"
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


def _check_stmt(stmt, declared: dict):
    if isinstance(stmt, VarDecl):
        return
    if isinstance(stmt, Assign):
        if stmt.var not in declared:
            raise ParseError(f"使用未声明变量: {stmt.var}")
        target = declared[stmt.var]
        if target == "bool":
            raise ParseError(f"bool 变量 {stmt.var} 只能赋布尔表达式")
        actual = _type_of(stmt.expr, declared)
        if actual != target and not (target == "bv32" and _fits(stmt.expr, "bv32")):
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
            _check_stmt(child, declared)
    elif isinstance(stmt, While):
        _check_bexpr(stmt.cond, declared)
        _check_bexpr(stmt.inv, declared)
        for child in stmt.body:
            _check_stmt(child, declared)
    elif isinstance(stmt, Skip):
        return
    else:
        raise ParseError(f"暂不支持的语句节点: {stmt!r}")


def _type_of(expr, declared: dict) -> str:
    if isinstance(expr, BExpr):
        raise ParseError("布尔表达式不能出现在算术表达式里")
    if isinstance(expr, Num):
        return "int"
    if isinstance(expr, Var):
        if expr.name not in declared:
            raise ParseError(f"使用未声明变量: {expr.name}")
        ty = declared[expr.name]
        if ty == "bool":
            raise ParseError(f"bool 变量 {expr.name} 不能出现在算术表达式中")
        return ty
    if isinstance(expr, BinOp):
        left = _type_of(expr.left, declared)
        right = _type_of(expr.right, declared)
        ty = _unify(left, right, expr.left, expr.right, "算术运算的操作数")
        if ty not in ("int", "bv32"):
            raise ParseError("算术运算的操作数必须是 int 或 bv32")
        if expr.op in ("div", "mod"):
            divisor = expr.right
            if not (isinstance(divisor, Num) and divisor.value > 0):
                raise ParseError(f"{expr.op} 的除数必须是正整数常量（符号除数会超出线性整数算术）")
            if ty == "bv32":
                raise ParseError(f"bv32 不支持 {expr.op}：位向量除法向零取整，与 Boogie 的欧几里得除法不同")
        return ty
    if isinstance(expr, Select):
        ty = _type_of(expr.map, declared)
        parts = split_map_type(ty)
        if parts is None:
            raise ParseError(f"对非 map 类型 {ty} 做下标访问")
        if _type_of(expr.index, declared) != parts[0] and not _fits(expr.index, parts[0]):
            raise ParseError(f"map 下标类型不匹配：期望 {parts[0]}")
        return parts[1]
    if isinstance(expr, Store):
        ty = _type_of(expr.map, declared)
        parts = split_map_type(ty)
        if parts is None:
            raise ParseError(f"对非 map 类型 {ty} 做下标更新")
        if _type_of(expr.index, declared) != parts[0] and not _fits(expr.index, parts[0]):
            raise ParseError(f"map 下标类型不匹配：期望 {parts[0]}")
        if _type_of(expr.value, declared) != parts[1] and not _fits(expr.value, parts[1]):
            raise ParseError(f"map 更新的值类型不匹配：期望 {parts[1]}")
        return ty
    raise ParseError(f"不支持的表达式节点: {expr!r}")


def _check_bexpr(expr, declared: dict):
    if isinstance(expr, BoolLit):
        return
    if isinstance(expr, BoolVar):
        if expr.name not in declared:
            raise ParseError(f"使用未声明变量: {expr.name}")
        if declared[expr.name] != "bool":
            raise ParseError(f"变量 {expr.name} 不是 bool，不能当布尔值用")
        return
    if isinstance(expr, Cmp):
        left = _type_of(expr.left, declared)
        right = _type_of(expr.right, declared)
        ty = _unify(left, right, expr.left, expr.right, "比较运算的操作数")
        if ty in ("int", "bv32"):
            return
        if split_map_type(ty) is not None and expr.op in ("==", "!="):
            return  # map 相等：逐点相等，交给 SMT 的数组外延性
        raise ParseError("比较运算的操作数必须是 int / bv32，或同类型的 map（仅支持 == 和 !=）")
    if isinstance(expr, (And, Or, Imp)):
        _check_bexpr(expr.left, declared)
        _check_bexpr(expr.right, declared)
        return
    if isinstance(expr, Not):
        _check_bexpr(expr.operand, declared)
        return
    if isinstance(expr, Quantifier):
        inner = dict(declared)
        bound = set()
        for name, ty in expr.vars:
            if ty != "int":
                raise ParseError(f"量词只支持绑定 int 变量，{name} 的类型是 {ty}")
            if name in declared:
                raise ParseError(f"量词绑定变量 {name} 与已声明变量重名")
            if name in bound:
                raise ParseError(f"量词绑定变量重复: {name}")
            bound.add(name)
            inner[name] = ty
        _check_bexpr(expr.body, inner)
        return
    raise ParseError(f"不支持的布尔表达式节点: {expr!r}")
