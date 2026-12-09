import triton
import triton.language as tl


@triton.jit
def tile_max_kernel(x_ptr, out_ptr, M, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    STRIDE: tl.constexpr):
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
    ensures: not mask or all(read(out_ptr, rows * 32) >= read(x_ptr, rows * 32 + j) for j in range(16))
    ensures: not mask or (read(out_ptr, rows * 32) == -2147483648 or any(read(out_ptr, rows * 32) == read(x_ptr, rows * 32 + j) for j in range(16)))
    """
    pid = tl.program_id(axis=0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = tl.arange(0, BLOCK_N)[None, :]
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < M
    x = tl.load(x_ptr + offs_m * STRIDE + offs_n)
    m = tl.max(x, axis=1)  # 每行在 16 列里取最大值，结果是一列
    tl.store(out_ptr + rows * STRIDE, m, mask=mask)
