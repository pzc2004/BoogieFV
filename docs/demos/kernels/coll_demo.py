# 集合通信演示（写错）：copy 的后条件多写了一个 1。
"""triton-fv
ranks: 4
collective: ar all_reduce(buf_ptr, add)
launch: fill; ar; copy
"""
import triton
import triton.language as tl


@triton.jit
def fill(buf_ptr, n, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: buf_ptr = 4
    ensures: read(buf_ptr, offs) == 1
    """
    offs = tl.arange(0, BLOCK)
    tl.store(buf_ptr + offs, 1)


@triton.jit
def copy(buf_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: buf_ptr = 4
    size: out_ptr = 4
    disjoint: buf_ptr out_ptr
    ensures: read(out_ptr, offs) == n_ranks + 1
    """
    offs = tl.arange(0, BLOCK)
    v = tl.load(buf_ptr + offs)
    tl.store(out_ptr + offs, v)
