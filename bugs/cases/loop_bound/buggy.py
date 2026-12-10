import triton
import triton.language as tl


@triton.jit
def window_sum_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    """滑动窗口求和：窗口宽 4，循环却只跑 3 次，最后一项没加进去。

    triton-fv
    const: BLOCK = 4
    size: x_ptr = n_elements + 3
    size: out_ptr = n_elements
    disjoint: x_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 4
    invariant: 0 <= i and i <= 3
    invariant: i != 0 or acc == 0
    invariant: mask or acc == 0
    invariant: i == 0 or not mask or read(out_ptr, offsets) == acc
    invariant: mask or read(out_ptr, offsets) == old_read(out_ptr, offsets)
    invariant: i != 1 or not mask or acc == read(x_ptr, offsets)
    invariant: i != 2 or not mask or acc == read(x_ptr, offsets) + read(x_ptr, offsets + 1)
    invariant: i != 3 or not mask or acc == read(x_ptr, offsets) + read(x_ptr, offsets + 1) + read(x_ptr, offsets + 2)
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(x_ptr, offsets + 1) + read(x_ptr, offsets + 2) + read(x_ptr, offsets + 3)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    acc = tl.full((BLOCK,), 0, tl.int32)
    for i in range(BLOCK - 1):  # 少跑一轮
        acc = acc + tl.load(x_ptr + offsets + i, mask=mask, other=0)
        tl.store(out_ptr + offsets, acc, mask=mask)
