"""triton-fv
ranks: 3
symmetric: in_ptr buf_ptr flag_ptr
launch: ring_ar
"""
import triton
import triton.language as tl
import triton_dist


@triton.jit
def ring_ar(in_ptr, buf_ptr, flag_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: in_ptr = 12
    size: buf_ptr = 12
    size: flag_ptr = 12
    size: out_ptr = 12
    disjoint: in_ptr out_ptr
    disjoint: buf_ptr in_ptr
    disjoint: buf_ptr flag_ptr
    disjoint: buf_ptr out_ptr
    disjoint: flag_ptr in_ptr
    disjoint: flag_ptr out_ptr
    assumes: n_programs0 == 1
    requires: read(flag_ptr, src1 * 4 + 0) == 0 and read(flag_ptr, src1 * 4 + 1) == 0 and read(flag_ptr, src1 * 4 + 2) == 0 and read(flag_ptr, src1 * 4 + 3) == 0
    release: read(buf_ptr, r * BLOCK + offs) == read(in_ptr, r * BLOCK + offs)
    release: read(buf_ptr, src1 * BLOCK + offs) == read(in_ptr, src1 * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src1), src1 * BLOCK + offs)
    release: read(buf_ptr, src2 * BLOCK + offs) == read(in_ptr, src2 * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src1), src2 * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src2), src2 * BLOCK + offs)
    release: read(buf_ptr, r * BLOCK + offs) == read(in_ptr, r * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src1), r * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src2), r * BLOCK + offs)
    ensures: read(out_ptr, r * BLOCK + offs) == read(in_ptr, r * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src1), r * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src2), r * BLOCK + offs)
    ensures: read(out_ptr, src1 * BLOCK + offs) == read(in_ptr, src1 * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src1), src1 * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src2), src1 * BLOCK + offs)
    ensures: read(out_ptr, src2 * BLOCK + offs) == read(in_ptr, src2 * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src1), src2 * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src2), src2 * BLOCK + offs)
    """
    pid = tl.program_id(axis=0)
    r = triton_dist.rank()
    nranks = triton_dist.num_ranks()
    src1 = (r + nranks - 1) % nranks
    src2 = (r + nranks - 2) % nranks
    dst = (r + 1) % nranks
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # 只初始化自己先发出去的那一块；别的块等邻居写过来
    tl.store(buf_ptr + r * BLOCK + offs, tl.load(in_ptr + r * BLOCK + offs))
    # 第 0 轮（reduce-scatter：收到的块与自己的输入相加）
    tl.store(triton_dist.symm_at(buf_ptr, dst) + r * BLOCK + offs, tl.load(buf_ptr + r * BLOCK + offs))
    tl.atomic_xchg(triton_dist.symm_at(flag_ptr, dst) + r * 4 + 0, 1, sem="release", scope="sys")
    while tl.atomic_add(flag_ptr + src1 * 4 + 0, 0, sem="acquire", scope="sys") == 0:
        pass
    got0 = tl.load(buf_ptr + src1 * BLOCK + offs)
    tl.store(buf_ptr + src1 * BLOCK + offs, got0 + tl.load(in_ptr + src1 * BLOCK + offs))
    # 第 1 轮（reduce-scatter：收到的块与自己的输入相加）
    tl.store(triton_dist.symm_at(buf_ptr, dst) + src1 * BLOCK + offs, tl.load(buf_ptr + src1 * BLOCK + offs))
    tl.atomic_xchg(triton_dist.symm_at(flag_ptr, dst) + r * 4 + 1, 1, sem="release", scope="sys")
    while tl.atomic_add(flag_ptr + src1 * 4 + 1, 0, sem="acquire", scope="sys") == 0:
        pass
    got1 = tl.load(buf_ptr + src2 * BLOCK + offs)
    tl.store(buf_ptr + src2 * BLOCK + offs, got1 + tl.load(in_ptr + src2 * BLOCK + offs))
    # 第 2 轮（all-gather：收到的已经是完整的和）
    tl.store(triton_dist.symm_at(buf_ptr, dst) + src2 * BLOCK + offs, tl.load(buf_ptr + src2 * BLOCK + offs))
    tl.atomic_xchg(triton_dist.symm_at(flag_ptr, dst) + r * 4 + 2, 1, sem="release", scope="sys")
    while tl.atomic_add(flag_ptr + src1 * 4 + 2, 0, sem="acquire", scope="sys") == 0:
        pass
    got2 = tl.load(buf_ptr + r * BLOCK + offs)
    tl.store(buf_ptr + r * BLOCK + offs, got2)
    # 第 3 轮（all-gather：收到的已经是完整的和）
    tl.store(triton_dist.symm_at(buf_ptr, dst) + r * BLOCK + offs, tl.load(buf_ptr + r * BLOCK + offs))
    tl.atomic_xchg(triton_dist.symm_at(flag_ptr, dst) + r * 4 + 3, 1, sem="release", scope="sys")
    while tl.atomic_add(flag_ptr + src1 * 4 + 3, 0, sem="acquire", scope="sys") == 0:
        pass
    got3 = tl.load(buf_ptr + src1 * BLOCK + offs)
    tl.store(buf_ptr + src1 * BLOCK + offs, got3)
    # 每块的最终和写进 out_ptr
    tl.store(out_ptr + r * BLOCK + offs, tl.load(buf_ptr + r * BLOCK + offs))
    tl.store(out_ptr + src1 * BLOCK + offs, tl.load(buf_ptr + src1 * BLOCK + offs))
    tl.store(out_ptr + src2 * BLOCK + offs, tl.load(buf_ptr + src2 * BLOCK + offs))
