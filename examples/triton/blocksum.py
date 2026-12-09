import triton
import triton.language as tl


@triton.jit
def blocksum_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: out_ptr = n_programs0
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements == n_programs0 * 128
    covers: out_ptr = r where 0 <= r and r < n_programs0
    tiles: r = pid
    ensures: read(out_ptr, pid) == sum(x_ptr, pid * 128, pid * 128 + 128)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    s = tl.sum(x, axis=0)  # 整个 tile 求和，结果是标量
    tl.store(out_ptr + pid, s)
