import triton
import triton.language as tl


@triton.jit
def tile_trans_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: x_ptr = 16
    size: out_ptr = 16
    disjoint: x_ptr out_ptr
    assumes: n_programs0 == 1
    tiles: m = rows, n = cols
    covers: out_ptr = m * 4 + n where 0 <= m and m < 4 and 0 <= n and n < 4
    ensures: read(out_ptr, rows * 4 + cols) == read(x_ptr, cols * 4 + rows)
    """
    pid = tl.program_id(axis=0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)[:, None]
    cols = tl.arange(0, BLOCK)[None, :]
    x = tl.load(x_ptr + rows * 4 + cols)
    tl.store(out_ptr + rows * 4 + cols, tl.trans(x))
