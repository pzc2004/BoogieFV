import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """按 int32 检查溢出，但前条件没有限制输入范围：两个很大的数相加会回绕。

    triton-fv
    overflow: int32
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: y_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr y_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    assumes: n_programs0 <= 16777216
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(y_ptr, offsets)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = x + y
    tl.store(out_ptr + offsets, out, mask=mask)
