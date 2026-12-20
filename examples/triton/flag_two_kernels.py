"""triton-fv
launch: producer_kernel; consumer_kernel
alias: consumer_kernel.flag_ptr producer_kernel.flag_ptr
"""
import triton
import triton.language as tl


@triton.jit
def producer_kernel(flag_ptr, x_ptr, data_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 4
    size: flag_ptr = 64
    size: x_ptr = n_elements
    size: data_ptr = n_elements
    disjoint: flag_ptr x_ptr data_ptr
    disjoint: flag_ptr data_ptr
    disjoint: x_ptr data_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    assumes: n_programs0 <= 16
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(data_ptr + offsets, x * 2, mask=mask)
    tl.atomic_xchg(flag_ptr + pid, 1, sem="release")  # 每个程序置一个标志


@triton.jit
def consumer_kernel(flag_ptr, data_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 4
    size: flag_ptr = 64
    size: data_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: flag_ptr data_ptr out_ptr
    disjoint: flag_ptr out_ptr
    disjoint: data_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    assumes: n_programs0 <= 16
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    if pid > 0:
        # 等上一个内核（producer_kernel）里的程序 pid - 1 置的标志：内核启动边界保证它已经跑完
        while tl.atomic_add(flag_ptr + pid - 1, 0, sem="acquire") == 0:
            pass
    d = tl.load(data_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, d + 1, mask=mask)
