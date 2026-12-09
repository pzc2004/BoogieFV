import triton
import triton.language as tl


@triton.jit
def softmax_rescale_kernel(m_ptr, m_new_ptr, out_ptr, BLOCK: tl.constexpr):
    """TensorLean 报过的 bug 模式（arXiv:2612.05654，Liger Kernel 的 online softmax）：
    前条件只排除了 NaN，没有排除两个操作数都是 -inf；这时 m - m_new = NaN。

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
    requires: not isnan(read(m_ptr, offs)) and not isnan(read(m_new_ptr, offs))
    """
    offs = tl.arange(0, BLOCK)
    m = tl.load(m_ptr + offs)
    m_new = tl.load(m_new_ptr + offs)
    tl.store(out_ptr + offs, m - m_new)
