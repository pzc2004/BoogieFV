"""集合通信算子当契约（第一阶段：host 侧在两个内核启动之间调用的 NCCL 算子）。

文件开头的 docstring 里写：

    ranks: 4
    collective: allreduce all_reduce(buf, add)
    launch: k1; allreduce; k2

launch: 的阶段描述每个 rank 上跑的顺序，阶段里出现 collective: 声明的名字就表示每个 rank
在这一阶段调用它。每个 rank 有自己的内存，别的 rank 的内存只在算子里被读写，所以跨 rank
的先后只来自算子：算子之前所有 rank 上的访问都先于它之后的访问。

验证器做三件事：

  1. 参与方一致：每个 rank 调用的算子序列相同（所有 rank 共用一条 launch:，所以自动成立）。
  2. 契约：算子之后，缓冲区在每个 rank 上等于各 rank 算子前的值按规定运算归约。下一个内核
     的逐 lane 过程在入口假设它。算子的实现（NCCL）不在验证范围内。
  3. 后条件传递：算子之前那个阶段的内核，它的 ensures 对每个 rank 都成立，经算子带给下一个
     内核（各 rank 算子前的内存是一张幽灵内存图 __pre：rank 号 -> 内存）。

rank 数是符号量 n_ranks，ranks: 给出上界：验证覆盖 1 到上界之间的任何 rank 数。归约按上界
展开成 ite(n_ranks > k, __pre[k][…], 单位元) 的和，Z3 不需要对 rank 数做归纳。
"""

import re

from .model import TritonError

# 种类 -> (参数名, …)
KINDS = {
    "all_reduce": ("buf", "op"),
    "broadcast": ("buf", "root"),
    "all_gather": ("in", "out"),
    "reduce_scatter": ("in", "out", "op"),
}
OPS = ("add", "max", "min")
MAX_RANKS = 8
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def check_collectives(module_spec: dict) -> None:
    """检查模块规约里的 ranks: 与 collective: 行本身。"""
    collectives = module_spec["collectives"]
    ranks = module_spec["ranks"]
    if ranks is not None and not (1 <= ranks <= MAX_RANKS):
        raise TritonError(f"ranks: 只支持 1 到 {MAX_RANKS} 之间的上界，遇到 {ranks}")
    if collectives and ranks is None:
        raise TritonError("有 collective: 行时要在文件开头的 docstring 里写 ranks: <rank 数上界>")
    for name, col in collectives.items():
        kind, args = col["kind"], col["args"]
        if kind not in KINDS:
            raise TritonError(f"collective: {name} 的种类 {kind} 不支持"
                              f"（支持 {'、'.join(sorted(KINDS))}）")
        if len(args) != len(KINDS[kind]):
            raise TritonError(f"collective: {name} 是 {kind}，需要写成 "
                              f"{kind}({', '.join(KINDS[kind])})")
        if kind in ("all_reduce", "reduce_scatter") and args[-1] not in OPS:
            raise TritonError(f"collective: {name} 的归约运算只能是 {' / '.join(OPS)}，遇到 {args[-1]}")
        if kind == "broadcast":
            if not re.fullmatch(r"\d+", args[1]) or not (0 <= int(args[1]) < (ranks or 0)):
                raise TritonError(f"collective: {name} 的 root 要是小于 ranks 上界的整数常量，遇到 {args[1]}")
        if kind in ("all_gather", "reduce_scatter") and args[0] == args[1]:
            raise TritonError(f"collective: {name} 的输入和输出不能是同一个缓冲区")


def written(col: dict) -> tuple:
    """算子写入的缓冲区。"""
    return {"all_reduce": (col["args"][0],), "broadcast": (col["args"][0],),
            "all_gather": (col["args"][1],), "reduce_scatter": (col["args"][1],)}[col["kind"]]


def buffers(col: dict) -> tuple:
    """算子读写的缓冲区（all_reduce / broadcast 的第二个参数是 root 或归约运算，不是缓冲区）。"""
    return col["args"][:1] if col["kind"] in ("all_reduce", "broadcast") else col["args"][:2]


def _reduce(expr: str, ranks: int, op: str) -> str:
    """各 rank 的 __pre[k][expr] 按 op 归约；rank 数不到 k 时那一项用单位元。"""
    if op == "add":
        return " + ".join(f"ite(n_ranks > {k}, __pre[{k}][{expr}], 0)" for k in range(ranks))
    text = "-2147483648" if op == "max" else "2147483647"
    for k in range(ranks):
        text = f"ite(n_ranks > {k}, __pre[{k}][{expr}], {text})"
    return text


def _subst_names(text: str, mapping: dict) -> str:
    return _IDENT.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def contract(name: str, col: dict, ranks: int, sizes: dict) -> list:
    """算子之后缓冲区的内容（下一个内核入口处的 assume 文本）。sizes 是该内核声明的缓冲区大小。"""
    kind, args = col["kind"], col["args"]
    if kind == "all_reduce":
        buf, op = args
        x = f"({buf} + i)"
        return [f"forall i: int :: 0 <= i && i < {sizes[buf]} ==> mem[{x}] == {_reduce(x, ranks, op)}"]
    if kind == "broadcast":
        buf, root = args
        x = f"({buf} + i)"
        return [f"n_ranks > {root}",
                f"forall i: int :: 0 <= i && i < {sizes[buf]} ==> mem[{x}] == __pre[{root}][{x}]"]
    if kind == "all_gather":
        src, dst = args
        s_in, s_out = sizes[src], sizes[dst]
        return [f"(n_ranks * {s_in}) <= {s_out}",
                f"forall k: int, i: int :: 0 <= k && k < n_ranks && 0 <= i && i < {s_in} ==>"
                f" mem[({dst} + (k * {s_in}) + i)] == __pre[k][({src} + i)]"]
    src, dst, op = args
    s_in, s_out = sizes[src], sizes[dst]
    x = f"({src} + (__rank * {s_out}) + i)"
    return [f"{s_in} == (n_ranks * {s_out})",
            f"forall i: int :: 0 <= i && i < {s_out} ==> mem[({dst} + i)] == {_reduce(x, ranks, op)}"]


def carry(prev: dict, kernel_name: str, params: set) -> list:
    """算子之前那个内核的 ensures 在每个 rank 上都成立（对每个 (rank, 程序号, lane)）。"""
    texts = prev["ensures_texts"]
    if not texts:
        return []
    forbidden = ("mem__old", "memf__old", "mem_r", "memf_r")
    for text in texts:
        for word in forbidden:
            if re.search(rf"\b{word}\b", text):
                raise TritonError(f"{kernel_name} 的后条件用到了 {word}（入口内存或只读视图），"
                                  f"无法带到集合通信算子之后")
    for pname in prev["params"]:
        if pname not in params and any(re.search(rf"\b{re.escape(pname)}\b", t) for t in texts):
            raise TritonError(f"{kernel_name} 的后条件提到参数 {pname}，而集合通信之后的内核没有同名参数"
                              f"（同名参数表示同一个缓冲区或标量）")
    ren = {"mem": "__pre[j]", "memf": "__pref[j]"}
    for g in prev["grid"]:
        ren[g] = f"__c_{g[2:]}"
    binders = ["j: int"] + [f"{ren[g]}: int" for g in prev["grid"]]
    conds = ["0 <= j && j < n_ranks"] + [f"0 <= {ren[g]} && {ren[g]} < {prev['grid'][g]}" for g in prev["grid"]]
    body = " && ".join(f"({_subst_names(t, ren)})" for t in texts)
    return [f"forall {', '.join(binders)} :: ({' && '.join(conds)}) ==> ({body})"]


def facts(ctx, ranks: int, earlier: list, reads: set):
    """内核入口处由更早的集合通信算子带来的事实。

    earlier 的每一项是 {"name", "col", "pre", "shadowed"}：算子、它的规约、算子之前那个阶段
    的内核（没有就是 None）、算子之后又被别的内核或算子写过的缓冲区（那些缓冲区的契约失效）。
    reads 是这个内核读过的指针。返回 {"assumes": [...], "pref": bool, "rank": bool}，没有适用的算子
    时返回 None。
    """
    assumes, needs_pref, needs_rank = [], False, False
    for item in earlier:
        col = item["col"]
        bufs = [b for b in written(col) if b in reads and b not in item["shadowed"]]
        if not bufs:
            continue
        for buf in buffers(col):
            if item["pre"] is not None and item["pre"]["dtypes"].get(buf) != ctx.dtypes.get(buf):
                raise TritonError(f"collective: {item['name']} 的缓冲区 {buf} 在算子前后的内核里类型不一致"
                                  f"（{item['pre']['name']} 里是 {item['pre']['dtypes'].get(buf) or 'int'}，"
                                  f"{ctx.kernel.name} 里是 {ctx.dtypes.get(buf) or 'int'}）")
            if buf not in ctx.pointers:
                raise TritonError(f"collective: {item['name']} 的缓冲区 {buf} 不是内核 {ctx.kernel.name} 的指针参数")
            if ctx.dtypes.get(buf) == "f32":
                raise TritonError(f"collective: {item['name']} 的缓冲区 {buf} 是 f32：浮点归约的顺序要写明，暂不支持")
            if buf not in ctx.sizes:
                raise TritonError(f"collective: {item['name']} 的缓冲区 {buf} 需要在 {ctx.kernel.name} 里用 size: 声明大小")
        for text in contract(item["name"], col, ranks, ctx.sizes):
            assumes.append(text)
            needs_rank = needs_rank or "__rank" in text
        if item["pre"] is not None:
            for text in carry(item["pre"], item["pre"]["name"], set(ctx.params)):
                assumes.append(text)
                needs_pref = needs_pref or "__pref" in text
    return {"assumes": assumes, "pref": needs_pref, "rank": needs_rank} if assumes else None
