import triton
import triton.language as tl


@triton.jit
def add_f32_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    dtype: x_ptr = f32
    dtype: y_ptr = f32
    dtype: out_ptr = f32
    size: x_ptr = n_elements
    size: y_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr y_ptr out_ptr
    overflow: f32
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    requires: not mask or (read(x_ptr, offsets) >= -1.0 and read(x_ptr, offsets) <= 1.0 and read(y_ptr, offsets) >= -1.0 and read(y_ptr, offsets) <= 1.0)
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(y_ptr, offsets)
    ensures: not mask or (read(out_ptr, offsets) >= -2.0 and read(out_ptr, offsets) <= 2.0)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)
