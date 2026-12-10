import triton
import triton.language as tl


@triton.jit
def stencil_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """相邻两项求和的 stencil：out[i] = x[i] + x[i+1]。结果却写回了 x_ptr。

    lane i 写 x[i]，lane i+1 要读 x[i+1]——它们是同一个地址，谁先谁后结果不同。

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
    tl.store(x_ptr + offsets, a + b, mask=mask)  # 原地写回：别的 lane 还在读这段输入
