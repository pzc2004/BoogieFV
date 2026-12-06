"""Boogie 核心子集的声明、作用域与基础类型检查。"""
from .imp_ast import (And, Assert, Assign, Assume, BinOp, BoolLit, Cmp, Havoc,
                      If, Imp, Not, Num, Or, Program, Skip, Var, VarDecl, While)
from .parser import ParseError


def check_boogie_program(program: Program, declarations: dict, modifies: list):
    declared = dict(declarations)
    for stmt in program.body:
        _collect_declarations(stmt, declared)
    _check_bexpr(program.pre, declared)
    _check_bexpr(program.post, declared)
    for stmt in program.body:
        _check_stmt(stmt, declared)
    for name in modifies:
        if name not in declared:
            raise ParseError(f"modifies 中出现未声明变量: {name}")


def _collect_declarations(stmt, declared: dict):
    if isinstance(stmt, VarDecl):
        if stmt.name in declared:
            raise ParseError(f"变量重复声明: {stmt.name}")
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
        _check_var(stmt.var, declared)
        _check_expr(stmt.expr, declared)
    elif isinstance(stmt, Havoc):
        _check_var(stmt.var, declared)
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


def _check_var(name: str, declared: dict):
    if name not in declared:
        raise ParseError(f"使用未声明变量: {name}")
    if declared[name] != "int":
        raise ParseError(f"当前验证器只支持 int 变量，变量 {name} 的类型为 {declared[name]}")


def _check_expr(expr, declared: dict):
    if isinstance(expr, Num):
        return
    if isinstance(expr, Var):
        _check_var(expr.name, declared)
        return
    if isinstance(expr, BinOp):
        _check_expr(expr.left, declared)
        _check_expr(expr.right, declared)
        return
    raise ParseError(f"不支持的表达式节点: {expr!r}")


def _check_bexpr(expr, declared: dict):
    if isinstance(expr, BoolLit):
        return
    if isinstance(expr, Cmp):
        _check_expr(expr.left, declared)
        _check_expr(expr.right, declared)
        return
    if isinstance(expr, (And, Or, Imp)):
        _check_bexpr(expr.left, declared)
        _check_bexpr(expr.right, declared)
        return
    if isinstance(expr, Not):
        _check_bexpr(expr.operand, declared)
        return
    raise ParseError(f"不支持的布尔表达式节点: {expr!r}")
