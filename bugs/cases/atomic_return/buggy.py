import triton
import triton.language as tl


@triton.jit
def slot_kernel(x_ptr, sum_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """所有 lane 往同一个计数器 sum_ptr[0] 上原子累加，并把"累加前读到的值"写到输出。

    累加前读到的值取决于这个 lane 排在第几个，所以每个输出元素写的是谁、写了什么
    都由调度顺序决定。内存访问本身是安全的，验证器查不出这个 bug。

    triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: sum_ptr = 1
    size: out_ptr = n_elements
    disjoint: x_ptr sum_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    old = tl.atomic_add(sum_ptr, x, mask=mask)
    tl.store(out_ptr + offsets, old, mask=mask)  # 原子操作的返回值依赖调度顺序
