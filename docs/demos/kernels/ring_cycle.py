# P2P 环形交换演示（写错）：先等后置位，每个 rank 都在等一个自己也在等的 rank。
"""triton-fv
ranks: 4
symmetric: buf_ptr flag_ptr
launch: ring
"""
import triton
import triton.language as tl
import triton_dist


@triton.jit
def ring(buf_ptr, flag_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """triton-fv
    const: BLOCK = 4
    size: buf_ptr = 8
    size: flag_ptr = 4
    size: out_ptr = 4
    disjoint: buf_ptr flag_ptr
    disjoint: buf_ptr out_ptr
    disjoint: flag_ptr out_ptr
    assumes: n_programs0 == 1
    requires: read(flag_ptr, src) == 0
    release: read(buf_ptr, offs + 4) == offs + 1
    ensures: read(out_ptr, offs) == offs + 1
    """
    pid = tl.program_id(axis=0)
    r = triton_dist.rank()
    nranks = triton_dist.num_ranks()
    dst = (r + 1) % nranks
    src = (r + nranks - 1) % nranks
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mine = offs + 1
    # 写到右边那个 rank 的对称缓冲区（后半段），然后置它的标志
    tl.store(triton_dist.symm_at(buf_ptr, dst) + 4 + offs, mine)
    # 等左边那个 rank 置本 rank 的标志，再读它写过来的那一段
    while tl.atomic_add(flag_ptr + src, 0, sem="acquire", scope="sys") == 0:
        pass
    tl.atomic_xchg(triton_dist.symm_at(flag_ptr, dst) + r, 1, sem="release", scope="sys")
    got = tl.load(buf_ptr + 4 + offs)
    tl.store(out_ptr + offs, got)
