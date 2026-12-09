import triton
import triton.language as tl


@triton.jit
def maxpool1d_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: x_ptr = n_elements + 3
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    requires: all(read(x_ptr, offsets + j) >= -2147483648 for j in range(4))
    invariant: 0 <= i and i <= 4
    invariant: acc >= -2147483648
    invariant: i != 0 or acc == -2147483648
    invariant: not mask or all(acc >= read(x_ptr, offsets + j) for j in range(i))
    invariant: i == 0 or not mask or any(acc == read(x_ptr, offsets + j) for j in range(i))
    ensures: not mask or all(read(out_ptr, offsets) >= read(x_ptr, offsets + j) for j in range(4))
    ensures: not mask or any(read(out_ptr, offsets) == read(x_ptr, offsets + j) for j in range(4))
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    acc = tl.full((BLOCK,), -2147483648, tl.int32)
    for i in range(BLOCK):
        v = tl.load(x_ptr + offsets + i, mask=mask, other=-2147483648)
        acc = tl.maximum(acc, v)
    tl.store(out_ptr + offsets, acc, mask=mask)
