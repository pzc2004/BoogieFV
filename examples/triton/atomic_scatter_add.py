import triton
import triton.language as tl


@triton.jit
def atomic_scatter_add_kernel(x_ptr, idx_ptr, out_ptr, n_elements, n_vocab, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: idx_ptr = n_elements
    size: out_ptr = n_vocab
    disjoint: x_ptr idx_ptr out_ptr
    assumes: n_elements >= 0 and n_vocab >= 0
    assumes: n_elements <= n_programs0 * 128
    requires: not mask or (0 <= read(idx_ptr, offsets) and read(idx_ptr, offsets) < n_vocab)
    ensures: all(read(out_ptr, i) == old_read(out_ptr, i) + atomic_sum(out_ptr, i) for i in range(n_vocab))
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    idx = tl.load(idx_ptr + offsets, mask=mask)
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.atomic_add(out_ptr + idx, x, mask=mask)  # 多个 lane 命中同一个下标时由硬件保证不丢更新
