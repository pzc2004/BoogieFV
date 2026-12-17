"""tl.atomic_add 的功能规约：顺序化的整核过程与它的适用条件检查。"""

import ast
import re
from .model import TritonError
from .syntax import _func_name, _parse_expr, _substitute


def _is_atomic_balance(text: str, ptr: str) -> bool:
    """ensures 里的每个 atomic_sum(p, e) 是否都写成 read(p, e) == old_read(p, e) + atomic_sum(p, e)。

    外面可以套 all(... for i in range(...)) 这样的有界量词。
    """
    node = _parse_expr(text)

    def call(n, name):
        return (isinstance(n, ast.Call) and _func_name(n.func) == name and len(n.args) == 2
                and isinstance(n.args[0], ast.Name) and n.args[0].id == ptr)

    balanced = set()
    for sub in ast.walk(node):
        if not (isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(sub.ops[0], ast.Eq)):
            continue
        left, right = sub.left, sub.comparators[0]
        if not (isinstance(right, ast.BinOp) and isinstance(right.op, ast.Add)):
            continue
        if call(left, "read") and call(right.left, "old_read") and call(right.right, "atomic_sum") \
                and ast.dump(right.left.args[1]) == ast.dump(left.args[1]) \
                == ast.dump(right.right.args[1]):
            balanced.add(id(right.right))
    total = sum(1 for sub in ast.walk(node)
                if isinstance(sub, ast.Call) and _func_name(sub.func) == "atomic_sum")
    return total > 0 and len(balanced) == total


def _check_atomic_functional(kernel, body, dtypes, sizes, declared, grid):
    """atomic_sum 功能规约目前只支持：只用原子加写入、没有循环、一维 grid、一个被写的 int 指针。"""
    if any(isinstance(n, ast.Call) and _func_name(n.func) == "tl.store" for n in ast.walk(kernel)):
        raise TritonError("atomic_sum 暂只支持只用 tl.atomic_add 写入的内核（没有 tl.store）")
    if any(isinstance(n, ast.For) for n in ast.walk(kernel)):
        raise TritonError("atomic_sum 暂不支持带循环的内核")
    if set(grid) != {"__pid0", "__lane0"}:
        raise TritonError("atomic_sum 暂只支持一维 grid 的内核")
    if any(a.op != "add" for a in body.accesses if a.kind == "atomic"):
        raise TritonError("atomic_sum 暂只支持 tl.atomic_add 写入的指针")
    atomic = sorted({a.ptr for a in body.accesses if a.kind == "atomic"})
    if len(atomic) != 1:
        raise TritonError("atomic_sum 暂只支持恰好一个被 tl.atomic_add 写入的指针")
    ptr = atomic[0]
    if ptr not in sizes:
        raise TritonError(f"atomic_sum 需要先用 size: 声明 {ptr} 的大小")
    if dtypes.get(ptr) == "f32":
        raise TritonError("atomic_sum 暂不支持浮点指针：浮点加法不满足结合律，结果取决于执行顺序")
    for a in body.accesses:
        if a.kind == "load" and a.ptr != ptr and frozenset((a.ptr, ptr)) not in declared:
            raise TritonError(f"atomic_sum 需要用 disjoint: 声明 {a.ptr} 与 {ptr} 不重叠")
        if a.kind == "atomic" and any(re.search(r"\b" + re.escape(name) + r"\b", a.value)
                                       for name in body.tainted):
            raise TritonError("atomic_sum 暂不支持依赖前一次 tl.atomic_add 返回值的贡献："
                              "那个值取决于执行顺序")


def _atomic_procedure(name, scalars, scalar_decl, dtypes, sizes, grid, assumes, disjoint_facts,
                      requires, ensures, body_text, inl_paths, ptr):
    """顺序化的整核过程：把 (pid, lane) 按固定顺序逐个执行一遍逐 lane 的读-改-写。

    未解释函数 __asum(a, k) 是"前 k 个 lane 对地址 a 的贡献之和"：循环不变式说 mem[a] 等于旧值加上
    __asum1(a, k)，每一步用 assume 的公理把它展开一次（递归出现的位置是 __asum1，避免无限展开）。
    因为 int 加法可交换，顺序化的结果与原子操作的真实执行顺序无关。
    """
    block = grid["__lane0"]
    total = f"(n_programs0 * {block})"
    k = "__k"
    decode = {"__pid0": f"({k} div {block})", "__lane0": f"({k} mod {block})"}
    terms = []
    for path in inl_paths:
        for a in path.accesses:
            if a.kind != "atomic":
                continue
            cond = " && ".join(f"({c})" for c in list(a.path) + ([a.mask] if a.mask else [])) or "true"
            terms.append(_substitute(f"ite(({cond}) && ({a.index} == a), {a.value}, 0)", decode))
    contrib = " + ".join(terms) or "0"
    size = sizes[ptr]
    lane_requires = " && ".join(f"({text})" for text in requires)
    decl = [scalar_decl(p) for p in scalars] + ["__pid0: int", "__lane0: int", "n_programs0: int",
                                               "n_programs1: int", "mem: [int]int", "mem__old: [int]int"]
    pre = [f"0 <= __pid0 && __pid0 < n_programs0", f"0 <= __lane0 && __lane0 < {block}",
           "mem == mem__old"] + assumes + disjoint_facts
    pre.append(f"forall a: int :: __asum1(a, {total}) == __asum(a, {total})")
    frame = f"forall a: int :: a < {ptr} || {ptr} + {size} <= a ==> mem[a] == mem__old[a]"
    # 每个 lane 的前条件：第 j 个 lane 就是 (j div BLOCK, j mod BLOCK)
    lane_inv = (f"forall j: int :: 0 <= j && j < {total} ==> "
                f"({_substitute(lane_requires, {'__pid0': f'(j div {block})', '__lane0': f'(j mod {block})'})})"
                if lane_requires else None)
    if lane_inv:
        pre.append(lane_inv)
    out = ["function __asum(a: int, k: int): int;", "function __asum1(a: int, k: int): int;",
           f"procedure {name}_atomic({', '.join(decl)})"]
    out += [f"  requires {c};" for c in pre]
    out += [f"  ensures {c};" for c in ensures + [frame]]
    out.append("{")
    out.append("  assume forall a: int :: __asum1(a, 0) == 0;")
    out.append(f"  var {k}: int;")
    out.append(f"  {k} := 0;")
    out.append(f"  while ({k} < {total})")
    out.append(f"    invariant 0 <= {k} && {k} <= {total};")
    out.append(f"    invariant forall a: int :: {ptr} <= a && a < {ptr} + {size} ==>"
               f" mem[a] == mem__old[a] + __asum1(a, {k});")
    out.append(f"    invariant {frame};")
    out.append(f"    invariant forall a: int :: __asum1(a, {total}) == __asum(a, {total});")
    if lane_inv:
        out.append(f"    invariant {lane_inv};")
    for text in assumes + disjoint_facts:
        out.append(f"    invariant {text};")
    out.append("  {")
    # 展开一步的公理与桥接等式都针对当前这一轮的 __k，所以放在循环体里 assume
    out.append(f"    assume forall a: int :: 0 <= {k} && {k} < {total} ==>"
               f" __asum1(a, {k} + 1) == __asum(a, {k}) + ({contrib});")
    out.append(f"    assume forall a: int :: __asum1(a, {k}) == __asum(a, {k});")   # 桥接：展开一步
    out.append(f"    __pid0 := {k} div {block};")
    out.append(f"    __lane0 := {k} mod {block};")
    if lane_requires:
        out.append(f"    assume {_substitute(lane_requires, decode)};")   # 当前 lane 的前条件
    out.append(body_text)
    out.append(f"    {k} := {k} + 1;")
    out.append("  }")
    out.append("}")
    return "\n".join(out)
