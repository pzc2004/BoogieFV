import triton
import triton.language as tl


@triton.jit
def layout_oob_fixed_kernel(x_ptr, out_ptr, M, N, BLOCK: tl.constexpr):
    """layout_oob 的修法：按一维偏移读。

    triton-fv
    const: BLOCK = 16
    size: x_ptr = M * N
    size: out_ptr = M * N
    disjoint: x_ptr out_ptr
    assumes: M >= 1 and N >= 1
    assumes: M * N <= n_programs0 * 16
    covers: out_ptr = i where 0 <= i and i < M * N
    tiles: i = offs
    ensures: not mask or read(out_ptr, offs) == read(x_ptr, offs)
    """
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)
