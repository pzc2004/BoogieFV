import triton
import triton.language as tl


@triton.jit
def publish_kernel(flag_ptr, x_ptr, data_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 4
    size: flag_ptr = 64
    size: x_ptr = n_elements
    size: data_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: flag_ptr x_ptr out_ptr
    disjoint: flag_ptr data_ptr
    disjoint: flag_ptr x_ptr
    disjoint: x_ptr data_ptr
    disjoint: data_ptr out_ptr
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    assumes: n_programs0 <= 16
    requires: pid <= 0 or read(flag_ptr, pid - 1) == 0
    release: not mask or read(data_ptr, offsets) == read(x_ptr, offsets) * 2
    ensures: pid != 0 or not mask or read(out_ptr, offsets) == read(x_ptr, offsets) * 4
    ensures: pid <= 0 or not mask or read(out_ptr, offsets) == read(x_ptr, offsets - BLOCK_SIZE) * 4
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(data_ptr + offsets, x * 2, mask=mask)
    # 发布：release 语义保证 data_ptr 的这一段对等它的程序可见
    tl.atomic_xchg(flag_ptr + pid, 1, sem="release")
    if pid > 0:
        # 等上一个程序发布（acquire 语义），再读它写下的那一段
        while tl.atomic_add(flag_ptr + pid - 1, 0, sem="acquire") == 0:
            pass
        d = tl.load(data_ptr + offsets - BLOCK_SIZE, mask=mask)
        tl.store(out_ptr + offsets, d * 2, mask=mask)
    else:
        tl.store(out_ptr + offsets, x * 4, mask=mask)
