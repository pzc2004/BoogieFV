import triton
import triton.language as tl


@triton.jit
def grouped_tiles_kernel(out_ptr, M, TILES: tl.constexpr, BLOCK: tl.constexpr):
    """TensorLean 报过的 bug 模式（arXiv:2612.05654，DeepGEMM 的 masked-grouped GEMM）：
    每个专家 g 的输出占 M 行，程序按 128 行的整块写；M 不是 128 的整数倍时，
    上一组的尾块写进了下一组的开头，两个程序同时写同一段地址。

    triton-fv
    const: TILES = 2
    const: BLOCK = 128
    assumes: M >= 1
    assumes: n_programs0 == 4   # 两个组、每组两块
    """
    pid = tl.program_id(axis=0)
    g = pid // TILES
    t = pid % TILES
    rows = t * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + g * M + rows, pid)  # 尾块没有按 M 截断
