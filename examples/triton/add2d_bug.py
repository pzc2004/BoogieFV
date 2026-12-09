import triton
import triton.language as tl


@triton.jit
def add2d_kernel(x_ptr, y_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                 STRIDE: tl.constexpr):
    """triton-fv
    const: BLOCK_M = 16
    const: BLOCK_N = 16
    const: STRIDE = 32
    size: x_ptr = 1024
    size: y_ptr = 1024
    size: out_ptr = 1024
    disjoint: x_ptr y_ptr out_ptr
    assumes: M >= 0 and N >= 0
    assumes: M <= n_programs0 * 16 and N <= n_programs1 * 16
    assumes: M <= 32 and N <= 32
    tiles: m = offs_m, n = offs_n
    covers: out_ptr = m * 32 + n where 0 <= m and m < M and 0 <= n and n < N
    ensures: not mask or read(out_ptr, offs_m * 32 + offs_n) == read(x_ptr, offs_m * 32 + offs_n) + read(y_ptr, offs_m * 32 + offs_n)
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = pid_n + tl.arange(0, BLOCK_N)[None, :]  # 漏乘 BLOCK_N：相邻程序的列区间重叠
    mask = (offs_m < M) and (offs_n < N)
    x = tl.load(x_ptr + offs_m * STRIDE + offs_n, mask=mask)
    y = tl.load(y_ptr + offs_m * STRIDE + offs_n, mask=mask)
    tl.store(out_ptr + offs_m * STRIDE + offs_n, x + y, mask=mask)
