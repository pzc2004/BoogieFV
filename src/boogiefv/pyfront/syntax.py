"""普通 Python 子集前端的语法小工具：找函数、读类型标注、读 docstring 规约、检查 return 的位置。"""

import ast

from .model import PythonError

SPEC_KEYS = {"requires", "ensures", "invariant", "decreases", "overflow"}
BIN_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "div", ast.Mod: "mod"}
CMP_OPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
           ast.Eq: "==", ast.NotEq: "!="}


def _func_name(func) -> str:
    if isinstance(func, ast.Attribute):
        base = func.value.id if isinstance(func.value, ast.Name) else "?"
        return f"{base}.{func.attr}"
    return func.id if isinstance(func, ast.Name) else "?"


def find_functions(tree) -> list:
    return [n for n in tree.body if isinstance(n, ast.FunctionDef)]


def is_docstring(stmt) -> bool:
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str))


def parse_expr(text: str):
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError as e:
        raise PythonError(f"规约表达式语法错误：{text!r}（{e.msg}）")


def annotation_type(node):
    """类型标注 -> "int" | "bool" | "list"（list[int]）；认不出来返回 None。"""
    if isinstance(node, ast.Name) and node.id in ("int", "bool"):
        return node.id
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) \
            and node.value.id == "list" and isinstance(node.slice, ast.Name) \
            and node.slice.id == "int":
        return "list"
    return None


def parse_spec(doc: str) -> dict:
    """函数 docstring 里的规约行：requires: / ensures: / invariant [<循环变量>]: /
    decreases [<循环变量>]: / overflow:。"""
    spec = {"requires": [], "ensures": [], "invariant": [], "decreases": [], "overflow": None}
    for raw in (doc or "").splitlines():
        line = raw.strip()
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key, rest = key.strip(), rest.strip()
        head = key.split()[0] if key else ""
        if head in ("invariant", "decreases"):
            name = key[len(head):].strip()
            if not rest:
                raise PythonError(f"{head} 行需要写成 {head}: <表达式> 或"
                                  f" {head} <循环变量>: <表达式>")
            spec[head].append((name or None, rest))
            continue
        if key not in SPEC_KEYS:
            continue
        if key in ("requires", "ensures"):
            spec[key].append(rest)
        elif key == "overflow":
            spec["overflow"] = rest
    return spec


def range_header(node):
    """for k in range(lo, hi, step) -> (变量名, 下界节点, 上界节点, 步长)。步长必须是正整数常量。"""
    if node.orelse:
        raise PythonError("for 不支持 else")
    if not isinstance(node.target, ast.Name):
        raise PythonError("for 的循环变量必须是单个变量")
    call = node.iter
    if not (isinstance(call, ast.Call) and _func_name(call.func) == "range"):
        raise PythonError("只支持 for k in range(...)（按列表下标遍历请写成 while）")
    args = call.args
    if len(args) == 1:
        lo, hi, step = ast.Constant(value=0), args[0], ast.Constant(value=1)
    elif len(args) == 2:
        lo, hi, step = args[0], args[1], ast.Constant(value=1)
    elif len(args) == 3:
        lo, hi, step = args
    else:
        raise PythonError("range 最多三个参数")
    if not (isinstance(step, ast.Constant) and isinstance(step.value, int)
            and not isinstance(step.value, bool) and step.value > 0):
        raise PythonError("range 的步长必须是正整数常量")
    return node.target.id, lo, hi, step.value


def assigned_names(stmts) -> list:
    """语句序列里会被改写的名字（按出现顺序）：赋值、增量赋值、列表元素赋值、append、for 的循环变量。"""
    names = []

    def add(name):
        if name not in names:
            names.append(name)

    def target_names(t):
        if isinstance(t, ast.Name):
            add(t.id)
        elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
            add(t.value.id)
        elif isinstance(t, ast.Tuple):
            for elt in t.elts:
                target_names(elt)
        else:
            raise PythonError("只支持给单个变量或列表元素赋值")

    def walk(body):
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    target_names(t)
            elif isinstance(stmt, ast.AnnAssign):
                target_names(stmt.target)
            elif isinstance(stmt, ast.AugAssign):
                target_names(stmt.target)
            elif isinstance(stmt, ast.If):
                walk(stmt.body)
                walk(stmt.orelse)
            elif isinstance(stmt, (ast.While, ast.For)):
                if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                    add(stmt.target.id)
                walk(stmt.body)
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) \
                    and isinstance(stmt.value.func, ast.Attribute) \
                    and stmt.value.func.attr == "append" \
                    and isinstance(stmt.value.func.value, ast.Name):
                add(stmt.value.func.value.id)

    walk(stmts)
    return names


def _has_return(stmt) -> bool:
    return any(isinstance(n, ast.Return) for n in ast.walk(stmt))


def ends_with_return(body) -> bool:
    if not body:
        return False
    last = body[-1]
    if isinstance(last, ast.Return):
        return True
    if isinstance(last, ast.If) and last.orelse:
        return ends_with_return(last.body) and ends_with_return(last.orelse)
    return False


def check_returns(body, ret):
    """return 只能出现在函数末尾：最后一条语句是 return，或者是各分支都以 return 结尾的 if / else。"""
    for stmt in body[:-1]:
        if _has_return(stmt):
            raise PythonError("return 只能出现在函数末尾（或各分支都以 return 结尾的 if / else）")
    last = body[-1] if body else None
    if isinstance(last, ast.If):
        if not ends_with_return(body):
            raise PythonError("函数以 if 结尾时，每个分支都必须以 return 结尾")
    elif not isinstance(last, ast.Return) and ret is not None:
        raise PythonError("函数必须以 return 结尾")
