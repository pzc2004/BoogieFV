import triton
import triton.language as tl


@triton.jit
def flag_chain_kernel(flag_ptr, x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 4
    size: flag_ptr = 64
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: flag_ptr x_ptr out_ptr
    disjoint: flag_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    assumes: n_programs0 <= 16
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) * 2
    """
    pid = tl.program_id(axis=0)
    if pid < n_programs0 - 1:
        # 故意写错：等的是下一个程序的标志，而下一个程序也在等它的下一个，
        # 最后一个等第一个——等待关系成环，死锁
        while tl.load(flag_ptr + pid + 1) == 0:
            pass
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * 2, mask=mask)
    tl.store(flag_ptr + pid, 1)
