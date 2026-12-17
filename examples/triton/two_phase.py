import triton
import triton.language as tl


@triton.jit
def two_phase_kernel(x_ptr, s_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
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
    ensures: not mask or read(out_ptr, offsets) == old_read(x_ptr, pid * BLOCK + (lane + 1) % BLOCK)
    """
    pid = tl.program_id(axis=0)
    lane = tl.arange(0, BLOCK)
    offsets = pid * BLOCK + lane
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(s_ptr + offsets, x, mask=mask)   # 第一段：每个 lane 写自己的那一格
    tl.debug_barrier()                        # 等同一个程序（block）里的 lane 都写完
    y = tl.load(s_ptr + pid * BLOCK + (lane + 1) % BLOCK, mask=mask)   # 第二段：读右边邻居写的那一格
    tl.store(out_ptr + offsets, y, mask=mask)
