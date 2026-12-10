import triton
import triton.language as tl


@triton.jit
def stencil_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """stencil 的修法：结果写到单独的输出缓冲区，输入保持不变。

    triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements + 1
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(x_ptr, offsets + 1)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(x_ptr + offsets, mask=mask)
    b = tl.load(x_ptr + offsets + 1, mask=mask)
    tl.store(out_ptr + offsets, a + b, mask=mask)
