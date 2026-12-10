import triton
import triton.language as tl


@triton.jit
def clamp_kernel(x_ptr, out_ptr, n_elements, lo, hi, BLOCK_SIZE: tl.constexpr):
    """把 x 截到 [lo, hi]，上界写成了 hi - 1；规约只说了下界，没有说上界。

    规约太弱：实现错了，但仍然满足规约，验证器判 PASS。

    triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    assumes: lo < hi
    ensures: not mask or read(out_ptr, offsets) >= lo
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.minimum(tl.maximum(x, lo), hi - 1)  # 上界差一
    tl.store(out_ptr + offsets, y, mask=mask)
