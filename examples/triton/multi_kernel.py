"""triton-fv
launch: scale_kernel; add_kernel relu_kernel
disjoint: add_kernel.out_ptr relu_kernel.out_ptr relu_kernel.x_ptr
disjoint: relu_kernel.out_ptr add_kernel.x_ptr add_kernel.y_ptr
"""
import triton
import triton.language as tl


@triton.jit
def scale_kernel(x_ptr, out_ptr, alpha, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) * alpha
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    out = x * alpha
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: y_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr y_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(y_ptr, offsets)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = x + y
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit
def relu_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    ensures: not mask or (read(x_ptr, offsets) > 0 and read(out_ptr, offsets) == read(x_ptr, offsets)) or (read(x_ptr, offsets) <= 0 and read(out_ptr, offsets) == 0)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    out = tl.where(x > 0, x, 0)
    tl.store(out_ptr + offsets, out, mask=mask)
