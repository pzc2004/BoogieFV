import triton
import triton.language as tl


@triton.jit
def loop_barrier_kernel(x_ptr, s_ptr, out_ptr, n_elements, STEPS, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: x_ptr = n_elements
    size: s_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr s_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    assumes: n_elements % 4 == 0
    assumes: STEPS >= 0 and STEPS <= 2
    barrier: not mask or read(s_ptr, offsets) == old_read(x_ptr, pid * BLOCK + (lane + k) % BLOCK) + k
    invariant: 0 <= k and k <= STEPS
    invariant: not mask or acc == old_read(x_ptr, pid * BLOCK + (lane + k) % BLOCK) + k
    ensures: not mask or read(out_ptr, offsets) == old_read(x_ptr, pid * BLOCK + (lane + STEPS) % BLOCK) + STEPS
    """
    pid = tl.program_id(axis=0)
    lane = tl.arange(0, BLOCK)
    offsets = pid * BLOCK + lane
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    acc = x
    for k in range(STEPS):
        tl.store(s_ptr + offsets, acc, mask=mask)
        tl.debug_barrier()
        acc = tl.load(s_ptr + pid * BLOCK + (lane + 1) % BLOCK, mask=mask) + 1
    tl.store(out_ptr + offsets, acc, mask=mask)
