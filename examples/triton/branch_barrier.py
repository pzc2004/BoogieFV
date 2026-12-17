import triton
import triton.language as tl


@triton.jit
def branch_barrier_kernel(x_ptr, s_ptr, out_ptr, n_elements, flag, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: x_ptr = n_elements
    size: s_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr s_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    assumes: n_elements % 4 == 0
    barrier: not mask or read(s_ptr, offsets) == old_read(x_ptr, offsets)
    ensures: flag <= 0 or not mask or read(out_ptr, offsets) == old_read(x_ptr, pid * BLOCK + (lane + 1) % BLOCK)
    ensures: flag > 0 or not mask or read(out_ptr, offsets) == old_read(x_ptr, offsets)
    """
    pid = tl.program_id(axis=0)
    lane = tl.arange(0, BLOCK)
    offsets = pid * BLOCK + lane
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    if flag > 0:      # 条件与 lane 无关：同一个程序的所有 lane 一起进这个分支、一起过 barrier
        tl.store(s_ptr + offsets, x, mask=mask)
        tl.debug_barrier()
        y = tl.load(s_ptr + pid * BLOCK + (lane + 1) % BLOCK, mask=mask)
    else:             # 没走 barrier：只能读到自己写的那一格
        tl.store(s_ptr + offsets, x, mask=mask)
        y = tl.load(s_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, y, mask=mask)
