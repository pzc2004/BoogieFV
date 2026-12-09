import triton
import triton.language as tl


@triton.jit
def relu_f32_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    dtype: x_ptr = f32
    dtype: out_ptr = f32
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    ensures: not mask or (read(x_ptr, offsets) > 0.0 and read(out_ptr, offsets) == read(x_ptr, offsets)) or (not (read(x_ptr, offsets) > 0.0) and read(out_ptr, offsets) == 0.0)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.where(x > 0.0, x, 0.0)  # x 是 NaN 时比较为假，输出 0.0
    tl.store(out_ptr + offsets, y, mask=mask)
