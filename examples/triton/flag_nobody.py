import triton
import triton.language as tl


@triton.jit
def flag_nobody_kernel(ready_ptr, x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 4
    size: ready_ptr = 64
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: ready_ptr x_ptr out_ptr
    disjoint: ready_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    assumes: n_programs0 <= 16
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) * 2
    """
    pid = tl.program_id(axis=0)
    # 故意写错：等 ready_ptr 里的标志，但内核里没有任何地方写 ready_ptr，永远等不到
    while tl.load(ready_ptr + pid) == 0:
        pass
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * 2, mask=mask)
