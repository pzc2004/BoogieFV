import triton
import triton.language as tl


@triton.jit
def kv_cache_spill_fixed_kernel(cache_ptr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr):
    """kv_cache_spill 的修法：只写槽位范围内的列。

    triton-fv
    const: HEAD_DIM = 80
    const: BLOCK_D = 96
    """
    head = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_D)
    tl.store(cache_ptr + head * HEAD_DIM + cols, cols, mask=cols < HEAD_DIM)
