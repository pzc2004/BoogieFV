# 锁不变式演示：临界区里 a 减一、b 加一，和保持 100。
import triton
import triton.language as tl


@triton.jit
def transfer_kernel(lock_ptr, a_ptr, b_ptr, n, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: lock_ptr = 1
    size: a_ptr = 1
    size: b_ptr = 1
    disjoint: lock_ptr a_ptr
    disjoint: lock_ptr b_ptr
    disjoint: a_ptr b_ptr
    assumes: n >= 1
    assumes: n <= n_programs0 * 4
    locks: lock_ptr
    lock_invariant: read(a_ptr, 0) + read(b_ptr, 0) == 100
    """
    pid = tl.program_id(axis=0)
    lane = tl.arange(0, BLOCK)
    if pid * BLOCK + lane < n:
        while tl.atomic_cas(lock_ptr, 0, 1, sem="acquire") != 0:
            pass
        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        tl.store(a_ptr, a - 1)
        tl.store(b_ptr, b + 1)
        tl.atomic_xchg(lock_ptr, 0, sem="release")
