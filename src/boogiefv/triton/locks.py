"""互斥锁：用原子操作做的自旋锁（locks: 声明）。

获取写成 while tl.atomic_cas(锁, 0, 1, sem="acquire") != 0: pass，释放写成
tl.atomic_xchg(锁, 0, sem="release")，两者之间的语句是临界区。locks: 行是人给的前提：同一时刻
至多一个 lane 持有这把锁。验证器检查的是用法：获取和释放成对出现在同一块里、临界区里不再等待、
锁指针只用于这两种原子操作；有了这些，持锁的 lane 一定能跑到释放，不存在死锁；临界区里的访存
之间有序，不要求地址互不相同。临界区里读别的 lane 写的数据不在验证范围内（读到的值是任意的）。
"""

from .flags import _int_literal
from .model import TritonError


def check_locks(ctx, inl_paths):
    """检查锁指针的访问：只能是释放锁的那次原子交换；每条路径结束时锁都已释放。"""
    if not ctx.locks:
        return
    for path in inl_paths:
        if path.lock_depth:
            raise TritonError("获取锁之后没有释放：获取和释放必须成对出现在同一块里")
        for a in path.accesses:
            if a.ptr in ctx.lock_protected and not a.cs:
                raise TritonError(f"指针 {a.ptr} 受锁保护（lock_invariant: 里读它），只能在临界区里访问，"
                                  f"第 {a.line} 行在临界区外")
            if a.ptr not in ctx.locks:
                continue
            if a.kind != "atomic" or a.op != "xchg" or a.mask is not None or a.in_loop \
                    or a.offset or _int_literal(a.value) != 0 or not a.ordering:
                raise TritonError(f"锁指针 {a.ptr} 只能用于获取（while tl.atomic_cas(锁, 0, 1, "
                                  f"sem=\"acquire\") != 0: pass）和释放（tl.atomic_xchg(锁, 0, "
                                  f"sem=\"release\")），第 {a.line} 行不是")
