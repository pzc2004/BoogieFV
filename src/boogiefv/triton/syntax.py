"""Triton 源码与 Boogie++ 文本之间的小工具：找内核、读下标、广播规则、路径枚举、文本替换。"""

import ast
import re
from .model import TritonError


def _unit_step(offset: str, lane: str) -> bool:
    """偏移表达式里 lane 是否恰好作为最外层加法的一项出现（步长为 1、没有乘法也没有减法）。"""
    try:
        node = ast.parse(offset, mode="eval").body
    except SyntaxError:
        return False
    terms = []

    def collect(n):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            collect(n.left)
            collect(n.right)
        else:
            terms.append(n)

    collect(node)
    if any(isinstance(t, ast.BinOp) and isinstance(t.op, ast.Sub) for t in terms):
        return False
    bare = [t for t in terms if isinstance(t, ast.Name) and t.id == lane]
    if len(bare) != 1:
        return False
    return not any(lane in {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
                   for t in terms if t is not bare[0])


def _func_name(func) -> str:
    if isinstance(func, ast.Attribute):
        base = func.value.id if isinstance(func.value, ast.Name) else "?"
        return f"{base}.{func.attr}"
    if isinstance(func, ast.Name):
        return func.id
    return "?"


def _is_triton_jit(decorator) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    return isinstance(target, ast.Attribute) and target.attr == "jit"


def _is_constexpr(annotation) -> bool:
    return (isinstance(annotation, ast.Attribute) and annotation.attr == "constexpr"
            and isinstance(annotation.value, ast.Name) and annotation.value.id == "tl")


def find_kernels(tree) -> list:
    return [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and any(_is_triton_jit(d) for d in n.decorator_list)]


def _barrier_calls(kernel) -> list:
    """内核里 tl.debug_barrier() 的调用节点，按源码顺序。"""
    calls = [n for n in ast.walk(kernel)
             if isinstance(n, ast.Call) and _func_name(n.func) == "tl.debug_barrier"]
    return sorted(calls, key=lambda n: (n.lineno, n.col_offset))


def find_kernel(tree) -> ast.FunctionDef:
    kernels = find_kernels(tree)
    if len(kernels) != 1:
        raise TritonError("需要恰好一个 @triton.jit 内核")
    return kernels[0]


def _uses_two_d(kernel) -> bool:
    """内核里出现了 [:, None] / [None, :] 这样的补维下标就算二维（补维的对象可以是
    tl.arange，也可以是 (k + tl.arange(0, BK)) 这样的一维 tile 表达式）。"""
    for node in ast.walk(kernel):
        if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Tuple):
            continue
        first, second = node.slice.elts
        if (_is_full_slice(first) and _is_none(second)) or (_is_none(first) and _is_full_slice(second)):
            return True
    return False


def _is_full_slice(node) -> bool:
    return (isinstance(node, ast.Slice) and node.lower is None
            and node.upper is None and node.step is None)


def _is_none(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _subscript_axis(slice_node) -> int:
    """[:, None] 标第 0 维，[None, :] 标第 1 维。"""
    if isinstance(slice_node, ast.Tuple) and len(slice_node.elts) == 2:
        first, second = slice_node.elts
        if _is_full_slice(first) and _is_none(second):
            return 0
        if _is_none(first) and _is_full_slice(second):
            return 1
    raise TritonError("下标只支持 [:, None]（第 0 维）和 [None, :]（第 1 维）")


def _broadcast(a: tuple, b: tuple) -> tuple:
    """按 NumPy 规则右对齐广播；形状里放的是长度文本，只用于比较。"""
    if len(a) != len(b) and min(len(a), len(b)) > 0:
        raise TritonError("一维 tile 与二维 tile 混用时 Triton 按右对齐广播；"
                          "请给 tl.arange 写上 [:, None] 或 [None, :]")
    n = max(len(a), len(b))
    pa = (1,) * (n - len(a)) + a
    pb = (1,) * (n - len(b)) + b
    out = []
    for x, y in zip(pa, pb):
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            raise TritonError(f"形状无法广播：{a} 与 {b}")
    return tuple(out)


def _loop_header(node, consts=None):
    """for k in range(lo, hi, step) -> (变量名, 下界节点, 上界节点, 步长)。

    步长必须是正整数常量：字面量，或 tl.constexpr 参数（consts 给出取值）。
    """
    if node.orelse:
        raise TritonError("for 不支持 else")
    if not isinstance(node.target, ast.Name):
        raise TritonError("for 的循环变量必须是单个变量")
    call = node.iter
    if not (isinstance(call, ast.Call) and _func_name(call.func) == "range"):
        raise TritonError("只支持 for k in range(...)")
    args = call.args
    if len(args) == 1:
        lo, hi, step = ast.Constant(value=0), args[0], ast.Constant(value=1)
    elif len(args) == 2:
        lo, hi, step = args[0], args[1], ast.Constant(value=1)
    elif len(args) == 3:
        lo, hi, step = args[0], args[1], args[2]
    else:
        raise TritonError("range 最多三个参数")
    if isinstance(step, ast.Constant) and isinstance(step.value, int) \
            and not isinstance(step.value, bool) and step.value > 0:
        return node.target.id, lo, hi, step.value
    if consts is not None and isinstance(step, ast.Name):
        value = consts.get(step.id)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return node.target.id, lo, hi, value
    raise TritonError("range 的步长必须是正整数常量")


def _assigned_names(stmts):
    """语句序列里被赋值的变量名（按出现顺序），包含分支和嵌套循环里的。"""
    names = []

    def add(name):
        if name not in names:
            names.append(name)

    def walk(body):
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        add(target.id)
                    else:
                        raise TritonError("只支持给单个变量赋值")
            elif isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.target, ast.Name):
                    add(stmt.target.id)
                else:
                    raise TritonError("只支持对单个变量做增量赋值")
            elif isinstance(stmt, ast.If):
                walk(stmt.body)
                walk(stmt.orelse)
            elif isinstance(stmt, ast.For):
                if isinstance(stmt.target, ast.Name):
                    add(stmt.target.id)
                walk(stmt.body)

    walk(stmts)
    return names


def _path_decisions(stmts, limit=16):
    """枚举内核体的全部分支组合。每条路径是一串 True/False，顺序与重放时遇到 if 的顺序一致。"""
    results = [[]]
    for stmt in stmts:
        if isinstance(stmt, ast.For):
            expanded = []
            for prefix in results:
                for tail in _path_decisions(stmt.body):
                    expanded.append(prefix + tail)
            results = expanded
            if len(results) > limit:
                raise TritonError(f"分支组合超过 {limit} 条")
        elif isinstance(stmt, ast.If):
            expanded = []
            for prefix in results:
                for decision in (True, False):
                    branch = stmt.body if decision else stmt.orelse
                    for tail in _path_decisions(branch):
                        expanded.append(prefix + [decision] + tail)
            results = expanded
            if len(results) > limit:
                raise TritonError(f"分支组合超过 {limit} 条")
    return results


def _free_names(node) -> list:
    return sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name)})


def _render(stmts):
    """把 (文本, 源码行号) 列表渲染成带缩进的代码，并给出 生成行号 -> 内核源码行号 的映射。"""
    out, lines = [], {}
    for text, src in stmts:
        for piece in text.split("\n"):
            out.append("  " + piece)
            if src:
                lines[len(out)] = src
    return "\n".join(out), lines


def _all_lines(text: str, src: int) -> dict:
    # 空过程体的 VC 行号是 0，一并映射
    return {i: src for i in range(0, text.count("\n") + 2)} if src else {}


def _rename(expr: str, suffix: str, names) -> str:
    """给内联表达式里的网格变量名加后缀，得到另一份副本。"""
    for name in names:
        expr = re.sub(r"\b" + re.escape(name) + r"\b", name + suffix, expr)
    return expr


def _tile_offset(expr: str):
    """把内联后的 tile 偏移拆成 (程序号所在轴, lane 所在轴, 块长)。

    接受 <程序号> * <常数> + <lane 下标>（两种顺序）、<程序号> + <lane 下标>（块长为 1）、
    单独的 <lane 下标>，以及没有 lane 的 <程序号> 和 <程序号> * <常数>（每个程序写一个地址）；
    程序号所在轴为 None 表示偏移里没有程序号，lane 所在轴为 None 表示偏移里没有 lane。
    不是这些形式时返回 None。
    """
    m = re.fullmatch(r"\(\(__pid(\d) \* (\d+)\) \+ __lane(\d)\)", expr)
    if m:
        return int(m.group(1)), int(m.group(3)), int(m.group(2))
    m = re.fullmatch(r"\(__lane(\d) \+ \(__pid(\d) \* (\d+)\)\)", expr)
    if m:
        return int(m.group(2)), int(m.group(1)), int(m.group(3))
    m = re.fullmatch(r"\(__pid(\d) \+ __lane(\d)\)", expr)
    if m:
        return int(m.group(1)), int(m.group(2)), 1
    m = re.fullmatch(r"__lane(\d)", expr)
    if m:
        return None, int(m.group(1)), 1
    m = re.fullmatch(r"__pid(\d)", expr)
    if m:
        return int(m.group(1)), None, 1
    m = re.fullmatch(r"\(__pid(\d) \* (\d+)\)", expr)
    if m:
        return int(m.group(1)), None, int(m.group(2))
    return None


def _linear_offset(expr: str):
    """把偏移表达式拆成 (程序号所在轴, lane 所在轴, 块长, 平移)：
    <程序号> * <块长> + <lane 下标> + <整数常量>。不是这种线性形式时返回 None。

    与 _tile_offset 相比，多认一个常数平移（同一个指针写两次、第二次的地址整体偏移一段）。
    """
    from ..ast_nodes import BinOp, Num, Var
    from ..boogie_parser import BoogieParser
    from ..parser import ParseError
    try:
        node = BoogieParser(expr).parse_aexpr()
    except ParseError:
        return None

    def linear(n):
        """(变量系数, 常数项)；非线性（变量乘变量、div、mod）时返回 None。"""
        if isinstance(n, Num):
            return {}, n.value
        if isinstance(n, Var):
            return {n.name: 1}, 0
        if isinstance(n, BinOp):
            left, right = linear(n.left), linear(n.right)
            if left is None or right is None:
                return None
            (lv, lc), (rv, rc) = left, right
            if n.op == "+":
                return {**lv, **{k: lv.get(k, 0) + v for k, v in rv.items()}}, lc + rc
            if n.op == "-":
                return {**lv, **{k: lv.get(k, 0) - v for k, v in rv.items()}}, lc - rc
            if n.op == "*":
                if not lv:
                    return {k: v * lc for k, v in rv.items()}, rc * lc
                if not rv:
                    return {k: v * rc for k, v in lv.items()}, lc * rc
        return None

    result = linear(node)
    if result is None:
        return None
    coeffs, const = result
    lanes = [name for name, c in coeffs.items() if re.fullmatch(r"__lane\d", name) and c == 1]
    pids = [(name, c) for name, c in coeffs.items() if re.fullmatch(r"__pid\d", name)]
    if len(lanes) != 1 or len(pids) != 1 or len(coeffs) != 2:
        return None
    (pid_name, block), = pids
    if not isinstance(block, int) or isinstance(block, bool) or block <= 0:
        return None
    if not isinstance(const, int) or isinstance(const, bool):
        return None
    return int(pid_name[-1]), int(lanes[0][-1]), block, const


def _affine_offset(expr: str):
    """把偏移表达式拆成 (程序号系数, lane 系数, 常数项)：a * __pid0 + b * __lane0 + c。

    只认一维 grid（__pid0 / __lane0），系数是整数常量；出现别的名字、div、mod 或变量乘变量时
    返回 None。标志指针的地址用它判断能不能自动取到"置位它的那个 lane"。
    """
    from ..ast_nodes import BinOp, Num, Var
    from ..boogie_parser import BoogieParser
    from ..parser import ParseError
    try:
        node = BoogieParser(expr).parse_aexpr()
    except ParseError:
        return None

    def linear(n):
        """(变量系数, 常数项)；不是整数线性形式时返回 None。"""
        if isinstance(n, Num):
            return {}, n.value
        if isinstance(n, Var):
            return {n.name: 1}, 0
        if isinstance(n, BinOp):
            left, right = linear(n.left), linear(n.right)
            if left is None or right is None:
                return None
            (lv, lc), (rv, rc) = left, right
            if n.op == "+":
                return {**lv, **{k: lv.get(k, 0) + v for k, v in rv.items()}}, lc + rc
            if n.op == "-":
                return {**lv, **{k: lv.get(k, 0) - v for k, v in rv.items()}}, lc - rc
            if n.op == "*":
                if not lv:
                    return {k: v * lc for k, v in rv.items()}, rc * lc
                if not rv:
                    return {k: v * rc for k, v in lv.items()}, lc * rc
        return None

    result = linear(node)
    if result is None:
        return None
    coeffs, const = result
    if not set(coeffs) <= {"__pid0", "__lane0"}:
        return None
    if any(isinstance(v, bool) or not isinstance(v, int) for v in coeffs.values()) \
            or isinstance(const, bool) or not isinstance(const, int):
        return None
    return coeffs.get("__pid0", 0), coeffs.get("__lane0", 0), const


def _as_sum(node):
    """把 a - b 改写成 a + (-b)：指针表达式 <指针> + 偏移 - 常数 也能按"多项相加"拆开。"""
    if isinstance(node, ast.BinOp):
        left, right = _as_sum(node.left), _as_sum(node.right)
        if isinstance(node.op, ast.Sub):
            return ast.BinOp(left=left, op=ast.Add(), right=ast.UnaryOp(op=ast.USub(), operand=right))
        return ast.BinOp(left=left, op=node.op, right=right)
    return node


def _substitute(expr: str, mapping: dict) -> str:
    for name, replacement in mapping.items():
        expr = re.sub(r"\b" + re.escape(name) + r"\b", replacement, expr)
    return expr


def _parse_expr(text: str):
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError as e:
        raise TritonError(f"规约表达式语法错误：{text!r}（{e.msg}）")
