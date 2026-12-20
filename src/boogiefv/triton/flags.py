"""自旋等待与标志指针：检查它们的写法。

等待写成 while tl.load(p + off) == c: pass（也可以是 !=），置位写成 tl.store(p + off, v)，
v 是整数常量。被某个等待读过的指针是标志指针，只能用于这两种访问。死锁检查的过程在
side_conditions._deadlock：每个等待标志的 lane 都有一个排名更小的 lane 先把它等的地址置成
能退出等待的值。
"""

import re

from .model import TritonError
from .syntax import _affine_offset


def _int_literal(text: str):
    """Boogie++ 文本是不是整数字面量（1、(-1)）；是就返回它的值。"""
    t = text.strip()
    while t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    return int(t) if re.fullmatch(r"-?\d+", t) else None


def check_flags(ctx, inl_paths):
    """检查标志指针的用法，返回 (等待列表, 置位列表)。

    置位列表的每一项是 (Access, (程序号系数, lane 系数, 常数项))。内核里没有自旋等待时返回
    ([], [])。各条重放路径上同一条语句只算一次。
    """
    flags = set()
    for path in inl_paths:
        flags |= path.flag_ptrs
    if not flags:
        return [], []
    if ctx.segmented:
        raise TritonError("自旋等待暂不支持与 tl.debug_barrier 同用")
    if set(ctx.grid) != {"__pid0", "__lane0"}:
        raise TritonError("自旋等待暂只支持一维 grid（一个程序号轴、一个 lane 轴）")
    if not str(ctx.grid["__lane0"]).isdigit():
        raise TritonError("自旋等待需要 lane 轴的块长是整数常量")

    waits, seen = [], set()
    for path in inl_paths:
        for w in path.waits:
            key = (w.line, w.ptr, w.index, w.op, w.value, tuple(w.path))
            if key in seen:
                continue
            seen.add(key)
            if _affine_offset(w.offset) is None:
                raise TritonError(f"第 {w.line} 行等待的标志地址 {w.offset} 只支持程序号与 lane 下标的"
                                  f"整数线性组合（<程序号> * <常数> + <lane 下标> + <常数>）")
            waits.append(w)

    releases, seen = [], set()
    for path in inl_paths:
        for a in path.accesses:
            if a.ptr not in flags:
                continue
            key = (a.line, a.index, a.value, tuple(a.path))
            if key in seen:
                continue
            seen.add(key)
            if a.kind != "store":
                raise TritonError(f"标志指针 {a.ptr} 只能用于自旋等待（while tl.load(...) == 常量: pass）"
                                  f"和置位（tl.store(..., 整数常量)），第 {a.line} 行不是")
            if a.mask is not None or a.in_loop:
                raise TritonError(f"第 {a.line} 行对标志指针 {a.ptr} 的写入不能带掩码，也不能写在循环里")
            if _int_literal(a.value) is None:
                raise TritonError(f"第 {a.line} 行对标志指针 {a.ptr} 的写入值必须是整数常量")
            form = _affine_offset(a.offset)
            if form is None or form[1] not in (0, 1):
                raise TritonError(f"第 {a.line} 行置位的标志地址 {a.offset} 只支持 <程序号> * <常数> + <常数>，"
                                  f"或再加一个 <lane 下标>")
            releases.append((a, form))
    return waits, releases
