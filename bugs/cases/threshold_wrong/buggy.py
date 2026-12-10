import triton
import triton.language as tl


@triton.jit
def clamp_kernel(x_ptr, out_ptr, n_elements, lo, hi, BLOCK_SIZE: tl.constexpr):
    """把 x 截到 [lo, hi]，上界却写成了 hi - 1.0。

    triton-fv
    const: BLOCK_SIZE = 128
    dtype: x_ptr = f32
    dtype: out_ptr = f32
    dtype: lo = f32
    dtype: hi = f32
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    assumes: isfinite(lo) and isfinite(hi) and lo <= hi
    requires: not mask or isfinite(read(x_ptr, offsets))
    ensures: not mask or (read(x_ptr, offsets) < lo and read(out_ptr, offsets) == lo) or (read(x_ptr, offsets) > hi and read(out_ptr, offsets) == hi) or (read(x_ptr, offsets) >= lo and read(x_ptr, offsets) <= hi and read(out_ptr, offsets) == read(x_ptr, offsets)) or (isnan(read(x_ptr, offsets)) and read(out_ptr, offsets) == lo)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.minimum(tl.maximum(x, lo), hi - 1.0)  # 上界差一
    tl.store(out_ptr + offsets, y, mask=mask)
