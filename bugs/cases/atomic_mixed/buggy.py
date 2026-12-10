import triton
import triton.language as tl


@triton.jit
def hist_kernel(x_ptr, idx_ptr, out_ptr, n_elements, n_bins, BLOCK_SIZE: tl.constexpr):
    """直方图：每个 lane 先把自己的 bin 清零（普通写），再原子累加。

    命中同一个 bin 的其它 lane 可能已经累加完了，清零会把它们的结果抹掉。

    triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: idx_ptr = n_elements
    size: out_ptr = n_bins
    disjoint: x_ptr idx_ptr out_ptr
    assumes: n_elements >= 0 and n_bins >= 0
    assumes: n_elements <= n_programs0 * 128
    requires: not mask or (0 <= read(idx_ptr, offsets) and read(idx_ptr, offsets) < n_bins)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    idx = tl.load(idx_ptr + offsets, mask=mask)
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + idx, 0, mask=mask)  # 清零用普通写，和原子加混用
    tl.atomic_add(out_ptr + idx, x, mask=mask)
