import triton
import triton.language as tl


@triton.jit
def exp_kernel(x_ptr, out_ptr, z_ptr, n_elements, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    dtype: x_ptr = f32
    dtype: out_ptr = f32
    dtype: z_ptr = f32
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    size: z_ptr = n_elements
    disjoint: x_ptr out_ptr z_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    requires: not mask or isfinite(read(x_ptr, offsets))
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) * 2.0
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x * 2.0, mask=mask)
    # 数学函数按未解释函数建模：z_ptr 的内容不在验证范围内，这里只验证访存、竞争与覆盖
    z = tl.exp(x) + tl.sqrt(tl.abs(x))
    tl.store(z_ptr + offsets, z, mask=mask)
