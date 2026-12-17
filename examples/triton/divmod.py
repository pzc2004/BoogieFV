import triton
import triton.language as tl


@triton.jit
def divmod_kernel(x_ptr, q_ptr, r_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: q_ptr = n_elements
    size: r_ptr = n_elements
    disjoint: x_ptr q_ptr r_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    ensures: not mask or read(q_ptr, offsets) == read(x_ptr, offsets) // 4
    ensures: not mask or read(r_ptr, offsets) == read(x_ptr, offsets) - 4 * read(q_ptr, offsets)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    q = x // 4                                    # 向零截断（C 的语义），不是 Python 的向下取整
    tl.store(q_ptr + offsets, q, mask=mask)
    tl.store(r_ptr + offsets, x - 4 * q, mask=mask)   # x % 4：余数与 x 同号
