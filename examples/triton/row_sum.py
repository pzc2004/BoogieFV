import triton
import triton.language as tl


@triton.jit
def row_sum_kernel(x_ptr, out_ptr, M, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, STRIDE: tl.constexpr):
    """triton-fv
    const: BLOCK_M = 16
    const: BLOCK_N = 16
    const: STRIDE = 32
    size: x_ptr = 1024
    size: out_ptr = 1024
    disjoint: x_ptr out_ptr
    assumes: M == n_programs0 * 16
    assumes: M <= 32
    covers: out_ptr = r * 32 where 0 <= r and r < M
    tiles: r = rows
    ensures: not mask or read(out_ptr, rows * 32) == sum(x_ptr, rows * 32, rows * 32 + 16)
    """
    pid = tl.program_id(axis=0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = tl.arange(0, BLOCK_N)[None, :]
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < M
    x = tl.load(x_ptr + offs_m * STRIDE + offs_n)
    s = tl.sum(x, axis=1)  # 每行 16 列求和，结果是一列
    tl.store(out_ptr + rows * STRIDE, s, mask=mask)
