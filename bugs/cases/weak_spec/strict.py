import triton
import triton.language as tl


@triton.jit
def clamp_kernel(x_ptr, out_ptr, n_elements, lo, hi, BLOCK_SIZE: tl.constexpr):
    """weak_spec 的带 bug 代码，一行实现都没改，只把规约补全。

    规约补全之后验证器就能拒收它——说明前面判 PASS 是规约太弱，不是验证器没能力。

    triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    assumes: lo < hi
    ensures: not mask or (read(x_ptr, offsets) < lo and read(out_ptr, offsets) == lo) or (read(x_ptr, offsets) > hi and read(out_ptr, offsets) == hi) or (read(x_ptr, offsets) >= lo and read(x_ptr, offsets) <= hi and read(out_ptr, offsets) == read(x_ptr, offsets))
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.minimum(tl.maximum(x, lo), hi - 1)  # 上界差一
    tl.store(out_ptr + offsets, y, mask=mask)
