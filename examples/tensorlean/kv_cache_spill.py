import triton
import triton.language as tl


@triton.jit
def kv_cache_spill_kernel(cache_ptr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr):
    """TensorLean 报过的 bug 模式（arXiv:2612.05654，FlashAttention-3 的 append_kv）：
    每个 head 的缓存槽只有 HEAD_DIM = 80 列，内核却按 96 列的 tile 写，
    后 16 列落到下一个 head 的槽位上，两个程序同时写同一段地址。

    triton-fv
    const: HEAD_DIM = 80
    const: BLOCK_D = 96
    """
    head = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_D)
    tl.store(cache_ptr + head * HEAD_DIM + cols, cols)
