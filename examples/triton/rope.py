import triton
import triton.language as tl


@triton.jit
def rope_kernel(x_ptr, out_ptr, n_elements, HALF: tl.constexpr, BLOCK: tl.constexpr):
    """triton-fv
    const: HALF = 4
    const: BLOCK = 2
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements == 8
    assumes: n_programs0 * 2 >= 8
    ensures: not mask or read(out_ptr, col) == old_read(x_ptr, col) + old_read(x_ptr, col + HALF)
    ensures: not mask or read(out_ptr, col + HALF) == old_read(x_ptr, col) - old_read(x_ptr, col + HALF)
    """
    pid = tl.program_id(axis=0)
    col = pid * BLOCK + tl.arange(0, BLOCK)
    mask = col < HALF
    # 每个 lane 处理一对元素 (col, col + HALF)，写成两次
    a = tl.load(x_ptr + col, mask=mask, other=0)
    b = tl.load(x_ptr + col + HALF, mask=mask, other=0)
    tl.store(out_ptr + col, a + b, mask=mask)
    tl.store(out_ptr + col + HALF, a - b, mask=mask)
