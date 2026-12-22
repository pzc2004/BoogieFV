# 集合通信演示：每个 rank 先把 buf_ptr 写成 1，all_reduce 求和之后 copy 读到的就是 rank 数。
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
    ensures: read(out_ptr, offs) == n_ranks
    """
    offs = tl.arange(0, BLOCK)
    v = tl.load(buf_ptr + offs)
    tl.store(out_ptr + offs, v)
