import triton
import triton.language as tl


@triton.jit
def softmax_rescale_fixed_kernel(m_ptr, m_new_ptr, out_ptr, BLOCK: tl.constexpr):
    """softmax_rescale 的修法：前条件把两个操作数都限制在有限范围内，差既不是 NaN 也不会溢出成无穷。

    triton-fv
    const: BLOCK = 16
    dtype: m_ptr = f32
    dtype: m_new_ptr = f32
    dtype: out_ptr = f32
    size: m_ptr = 16
    size: m_new_ptr = 16
    size: out_ptr = 16
    disjoint: m_ptr m_new_ptr out_ptr
    overflow: f32
    requires: read(m_ptr, offs) >= -1e38 and read(m_ptr, offs) <= 1e38
    requires: read(m_new_ptr, offs) >= -1e38 and read(m_new_ptr, offs) <= 1e38
    ensures: isfinite(read(out_ptr, offs))
    """
    offs = tl.arange(0, BLOCK)
    m = tl.load(m_ptr + offs)
    m_new = tl.load(m_new_ptr + offs)
    tl.store(out_ptr + offs, m - m_new)
