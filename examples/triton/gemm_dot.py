import triton
import triton.language as tl


@triton.jit
def gemm_kernel(a_ptr, b_ptr, c_ptr, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                BLOCK_K: tl.constexpr):
    """triton-fv
    const: BLOCK_M = 4
    const: BLOCK_N = 4
    const: BLOCK_K = 4
    dtype: a_ptr = f32
    dtype: b_ptr = f32
    dtype: c_ptr = f32
    size: a_ptr = 16
    size: b_ptr = 16
    size: c_ptr = 16
    disjoint: a_ptr b_ptr c_ptr
    assumes: K == 4
    assumes: n_programs0 == 1
    tiles: m = rows, n = cols
    covers: c_ptr = m * 4 + n where 0 <= m and m < 4 and 0 <= n and n < 4
    invariant: k >= 0 and k <= K and k % 4 == 0
    """
    pid = tl.program_id(axis=0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    cols = tl.arange(0, BLOCK_N)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + rows * 4 + (k + tl.arange(0, BLOCK_K))[None, :])
        b = tl.load(b_ptr + (k + tl.arange(0, BLOCK_K))[:, None] * 4 + cols)
        acc += tl.dot(a, b)   # 结果按未解释函数建模：只验证访存、竞争与覆盖，不验证数值
    tl.store(c_ptr + rows * 4 + cols, acc)
