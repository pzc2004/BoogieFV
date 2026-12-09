import triton
import triton.language as tl


@triton.jit
def grouped_tiles_fixed_kernel(out_ptr, M, TILES: tl.constexpr, BLOCK: tl.constexpr):
    """grouped_tiles 的修法：尾块按 M 截断，各组写的行不再重叠。

    triton-fv
    const: TILES = 2
    const: BLOCK = 128
    assumes: M >= 1
    assumes: n_programs0 == 4   # 两个组、每组两块
    """
    pid = tl.program_id(axis=0)
    g = pid // TILES
    t = pid % TILES
    rows = t * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + g * M + rows, pid, mask=rows < M)
