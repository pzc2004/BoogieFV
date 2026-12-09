import triton
import triton.language as tl


@triton.jit
def unwritten_tail_fixed_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """unwritten_tail 的修法：掩码覆盖整个输出。

    triton-fv
    const: BLOCK_M = 16
    const: BLOCK_N = 16
    size: x_ptr = M * N
    size: out_ptr = M * N
    disjoint: x_ptr out_ptr
    assumes: M >= 1 and N >= 1
    assumes: M <= n_programs0 * 16 and N <= n_programs1 * 16
    covers: out_ptr = r * N + c where 0 <= r and r < M and 0 <= c and c < N
    tiles: r = pid_m * 16 + __lane0
    tiles: c = pid_n * 16 + __lane1
    ensures: not mask or read(out_ptr, rows * N + cols) == read(x_ptr, rows * N + cols)
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    mask = (rows < M) and (cols < N)
    x = tl.load(x_ptr + rows * N + cols, mask=mask)
    tl.store(out_ptr + rows * N + cols, x, mask=mask)
