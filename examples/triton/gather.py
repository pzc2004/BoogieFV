import triton
import triton.language as tl


@triton.jit
def gather_kernel(x_ptr, idx_ptr, out_ptr, n_elements, n_vocab, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_vocab
    size: idx_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr idx_ptr out_ptr
    assumes: n_elements >= 0 and n_vocab >= 0
    assumes: n_elements <= n_programs0 * 128
    requires: not mask or (0 <= read(idx_ptr, offsets) and read(idx_ptr, offsets) < n_vocab)
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, read(idx_ptr, offsets))
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    idx = tl.load(idx_ptr + offsets, mask=mask)
    x = tl.load(x_ptr + idx, mask=mask)
    tl.store(out_ptr + offsets, x, mask=mask)
