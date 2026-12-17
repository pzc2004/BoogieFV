"""GPU 对照测试：在真实 GPU 上运行 examples/triton 里的内核，与纯 Python 参考实现比对。

只在带 GPU 的环境里运行（需要 triton 和 NVIDIA 驱动），验证器本身不依赖它。
显存用 ctypes 直接调 libcudart 申请，不依赖 torch。

用法：
    CUDA_VISIBLE_DEVICES=0 python tools/gpu_diff.py

注意：Triton 3.0 首次运行时会用 setuptools 现场编译一个小扩展，而 setuptools 会读当前目录的
pyproject.toml。所以在含 pyproject.toml 的目录里直接运行会报错，先 cd 到别的目录再跑。

期望：验证通过的内核与参考实现一致；clamp / add_f32 / relu_f32 用 numpy 的 float32 算参考值；vector_add_bug 的输出与参考不一致；
oob 内核改写了 n 之后的哨兵元素（越界写入确实发生）；add2d_bug 漏写最后几列，
漏写的元素个数与"列方向的程序数 + 块长 - 1"对得上；scatter_add 在两个 lane 命中
同一个下标时丢更新（同一 warp 内先读后写，结果与顺序参考不符）；atomic_scatter_add
用原子加，不丢更新，与顺序参考一致。
"""
import ctypes
import importlib.util
import pathlib
import random
import sys

import numpy as np
import triton

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples" / "triton"
BLOCK = 128
SIZES = [0, 1, 127, 128, 129, 1000]
BLOCK_M = BLOCK_N = 16
STRIDE = 32
SHAPES = [(0, 0), (1, 1), (15, 17), (16, 16), (17, 17), (18, 18), (20, 5), (5, 20), (32, 32)]
PAD = 256            # 给越界内核预留的额外空间，避免真的写到未分配显存
VOCAB = 64           # gather / scatter_add 的表大小
SENTINEL = -999999
F_SENTINEL = -999999.0   # f32 哨兵值（999999 在单精度里可以精确表示）

cudart = ctypes.CDLL("libcudart.so")
cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaMalloc.restype = ctypes.c_int
cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
cudart.cudaMemcpy.restype = ctypes.c_int
cudart.cudaFree.argtypes = [ctypes.c_void_p]
cudart.cudaDeviceSynchronize.restype = ctypes.c_int
H2D, D2H = 1, 2


def check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} 失败，错误码 {rc}")


class _DType:
    """dtype 占位对象。Triton 3.0 只对非 str 的 key 做 torch 名到 Triton 名的映射，
    字符串会被原样当成类型名而报错，所以这里不能用普通 str。"""

    def __init__(self, name):
        self._name = name

    def __str__(self):
        return self._name

    def __repr__(self):
        return self._name

    def __hash__(self):
        return hash(self._name)

    def __eq__(self, other):
        return isinstance(other, _DType) and other._name == self._name


class DevArray:
    """只暴露 Triton 需要的两个属性：dtype（决定指针类型）和 data_ptr()。"""

    def __init__(self, n, float32=False):
        self.n = n
        self.dtype = _DType("torch.float32" if float32 else "torch.int32")
        self.ptr = ctypes.c_void_p()
        check(cudart.cudaMalloc(ctypes.byref(self.ptr), ctypes.c_size_t(max(n, 1) * 4)),
              "cudaMalloc")

    def data_ptr(self):
        return self.ptr.value

    def free(self):
        cudart.cudaFree(self.ptr)


def to_device(values, float32=False):
    dev = DevArray(len(values), float32)
    ctype = ctypes.c_float if float32 else ctypes.c_int
    host = (ctype * len(values))(*values)
    check(cudart.cudaMemcpy(dev.ptr, host, ctypes.c_size_t(len(values) * 4), H2D), "H2D")
    return dev


def from_device(dev, float32=False):
    ctype = ctypes.c_float if float32 else ctypes.c_int
    host = (ctype * dev.n)()
    check(cudart.cudaMemcpy(host, dev.ptr, ctypes.c_size_t(dev.n * 4), D2H), "D2H")
    return list(host)


def load_kernel(module_name, kernel_name):
    path = EXAMPLES / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"triton_example_{module_name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, kernel_name)


def random_values(n, rng):
    return [rng.randint(-1000, 1000) for _ in range(n)]


def padded(n, rng):
    """长度 n + PAD 的随机数组，后 PAD 个是哨兵值，用来观察越界写入。"""
    return random_values(n, rng) + [SENTINEL] * PAD


def launch(kernel, args, n, *extra):
    kernel[(triton.cdiv(n, BLOCK),)](*args, n, *extra, BLOCK_SIZE=BLOCK)
    check(cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")


def run_vector_add(kernel, n, rng):
    x, y = random_values(n, rng), random_values(n, rng)
    dx, dy = to_device(x), to_device(y)
    dout = to_device(padded(n, rng))
    launch(kernel, (dx, dy, dout), n)
    out = from_device(dout)
    bad = sum(1 for i in range(n) if out[i] != x[i] + y[i])
    bad += sum(1 for i in range(n, n + PAD) if out[i] != SENTINEL)
    dx.free(); dy.free(); dout.free()
    return bad


def run_scale(kernel, n, rng):
    x = random_values(n, rng)
    alpha = rng.randint(-7, 7)
    dx, dout = to_device(x), to_device(padded(n, rng))
    launch(kernel, (dx, dout, alpha), n)
    out = from_device(dout)
    bad = sum(1 for i in range(n) if out[i] != x[i] * alpha)
    bad += sum(1 for i in range(n, n + PAD) if out[i] != SENTINEL)
    dx.free(); dout.free()
    return bad


def run_relu(kernel, n, rng):
    x = random_values(n, rng)
    dx, dout = to_device(x), to_device(padded(n, rng))
    launch(kernel, (dx, dout), n)
    out = from_device(dout)
    bad = sum(1 for i in range(n) if out[i] != max(x[i], 0))
    bad += sum(1 for i in range(n, n + PAD) if out[i] != SENTINEL)
    dx.free(); dout.free()
    return bad


def run_inplace_add(kernel, n, rng):
    x, y = random_values(n, rng), random_values(n, rng)
    dx, dy = to_device(x), to_device(y)
    launch(kernel, (dx, dy), n)
    out = from_device(dx)
    bad = sum(1 for i in range(n) if out[i] != x[i] + y[i])
    dx.free(); dy.free()
    return bad


def run_divmod(kernel, n, rng):
    """divmod.py：q = x // 4（向零截断），r = x - 4 * q（与 x 同号的余数）。"""
    x = random_values(n, rng)
    dx, dq, dr = to_device(x), to_device(padded(n, rng)), to_device(padded(n, rng))
    launch(kernel, (dx, dq, dr), n)
    q, r = from_device(dq), from_device(dr)
    bad = 0
    for i in range(n):
        expected = -((-x[i]) // 4) if x[i] < 0 else x[i] // 4
        bad += (q[i] != expected) + (r[i] != x[i] - 4 * expected)
    bad += sum(1 for i in range(n, n + PAD) if q[i] != SENTINEL or r[i] != SENTINEL)
    dx.free(); dq.free(); dr.free()
    return bad


def run_oob(kernel, n, rng):
    """没有掩码的内核：返回被改写的哨兵元素个数（期望大于 0）。"""
    x = random_values(n, rng)
    dx, dout = to_device(x), to_device(padded(n, rng))
    launch(kernel, (dx, dout), n)
    out = from_device(dout)
    touched = sum(1 for i in range(n, n + PAD) if out[i] != SENTINEL)
    dx.free(); dout.free()
    return touched


def run_gather(kernel, n, rng):
    table = random_values(VOCAB, rng)
    idx = [rng.randrange(VOCAB) for _ in range(n)]
    dtable, didx, dout = to_device(table), to_device(idx), to_device(padded(n, rng))
    launch(kernel, (dtable, didx, dout), n, VOCAB)
    out = from_device(dout)
    bad = sum(1 for i in range(n) if out[i] != table[idx[i]])
    bad += sum(1 for i in range(n, n + PAD) if out[i] != SENTINEL)
    dtable.free(); didx.free(); dout.free()
    return bad


def scatter_add_collides(kernel, n, rng):
    """本组随机下标里是否存在两个 lane 命中同一个下标（存在则一定丢更新）。"""
    return len({rng.randrange(VOCAB) for _ in range(n)}) < n


def run_scatter_add(kernel, n, rng):
    x = random_values(n, rng)
    idx = [rng.randrange(VOCAB) for _ in range(n)]
    dx, didx, dout = to_device(x), to_device(idx), to_device([0] * VOCAB)
    launch(kernel, (dx, didx, dout), n, VOCAB)
    out = from_device(dout)
    expected = [0] * VOCAB
    for i in range(n):
        expected[idx[i]] += x[i]
    dx.free(); didx.free(); dout.free()
    return count_bad(out, expected)


def run_window_sum(kernel, n, rng):
    """窗口为 4 的滑动求和：循环里每轮写同一个地址。"""
    x = random_values(n + 3, rng)
    dx, dout = to_device(x), to_device(padded(n, rng))
    kernel[(triton.cdiv(n, 4),)](dx, dout, n, BLOCK=4)
    check(cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
    out = from_device(dout)
    bad = sum(1 for i in range(n) if out[i] != sum(x[i:i + 4]))
    bad += sum(1 for i in range(n, n + PAD) if out[i] != SENTINEL)
    dx.free(); dout.free()
    return bad


def float_values(n, rng, low=-1.0, high=1.0):
    return [np.float32(rng.uniform(low, high)) for _ in range(n)]


def float_padded(n, rng):
    """长度 n + PAD 的 f32 数组，后 PAD 个是哨兵值。"""
    return float_values(n, rng) + [np.float32(F_SENTINEL)] * PAD


def run_clamp(kernel, n, rng):
    """clamp.py：f32 的 tl.maximum / tl.minimum（maxNum / minNum），把 x 限制在 [lo, hi]。"""
    lo, hi = -0.5, 0.5   # 传 Python float：Triton 把 numpy 标量当成了别的类型
    x = float_values(n, rng, -2.0, 2.0)
    dx, dout = to_device(x, True), to_device(float_padded(n, rng), True)
    launch(kernel, (dx, dout), n, lo, hi)
    out = from_device(dout, True)
    bad = sum(1 for i in range(n) if out[i] != min(max(x[i], lo), hi))
    bad += sum(1 for i in range(n, n + PAD) if out[i] != F_SENTINEL)
    dx.free(); dout.free()
    return bad


def run_add_f32(kernel, n, rng):
    """add_f32.py：f32 加法，参考值用 numpy 的 float32 运算（单次舍入）。"""
    x, y = float_values(n, rng), float_values(n, rng)
    dx, dy, dout = to_device(x, True), to_device(y, True), to_device(float_padded(n, rng), True)
    launch(kernel, (dx, dy, dout), n)
    out = from_device(dout, True)
    bad = sum(1 for i in range(n) if out[i] != np.float32(x[i] + y[i]))
    bad += sum(1 for i in range(n, n + PAD) if out[i] != F_SENTINEL)
    dx.free(); dy.free(); dout.free()
    return bad


def run_relu_f32(kernel, n, rng):
    """relu_f32.py：x > 0 时输出 x，否则输出 0.0。"""
    x = float_values(n, rng, -2.0, 2.0)
    dx, dout = to_device(x, True), to_device(float_padded(n, rng), True)
    launch(kernel, (dx, dout), n)
    out = from_device(dout, True)
    bad = sum(1 for i in range(n) if out[i] != (x[i] if x[i] > 0 else np.float32(0.0)))
    bad += sum(1 for i in range(n, n + PAD) if out[i] != F_SENTINEL)
    dx.free(); dout.free()
    return bad


def run_tile_max(kernel, M, rng):
    """tile_max.py：每个程序处理 16 行 x 16 列，out[r * 32] = 这一行 16 列里的最大值。"""
    x = matrix(rng)
    dx, dout = to_device(x), to_device([SENTINEL] * (STRIDE * STRIDE))
    kernel[(triton.cdiv(M, 16),)](dx, dout, M, BLOCK_M=16, BLOCK_N=16, STRIDE=STRIDE)
    check(cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
    out = from_device(dout)
    expected = [SENTINEL] * (STRIDE * STRIDE)
    for r in range(M):
        expected[r * STRIDE] = max(x[r * STRIDE + n] for n in range(16))
    dx.free(); dout.free()
    return count_bad(out, expected)


def run_row_sum(kernel, M, rng):
    """row_sum.py：每个程序处理 16 行 x 16 列，out[r * 32] = 这一行 16 列之和。"""
    x = matrix(rng)
    dx, dout = to_device(x), to_device([SENTINEL] * (STRIDE * STRIDE))
    kernel[(triton.cdiv(M, 16),)](dx, dout, M, BLOCK_M=16, BLOCK_N=16, STRIDE=STRIDE)
    check(cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
    out = from_device(dout)
    expected = [SENTINEL] * (STRIDE * STRIDE)
    for r in range(M):
        expected[r * STRIDE] = sum(x[r * STRIDE + n] for n in range(16))
    dx.free(); dout.free()
    return count_bad(out, expected)


def run_blocksum(kernel, n, rng):
    """blocksum.py：每个程序把 128 个元素相加，out[pid] = 这一块的和。"""
    x = random_values(n, rng)
    blocks = triton.cdiv(n, BLOCK)
    dx, dout = to_device(x), to_device([SENTINEL] * blocks)
    kernel[(blocks,)](dx, dout, n, BLOCK_SIZE=BLOCK)
    check(cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
    out = from_device(dout)
    bad = sum(1 for b in range(blocks) if out[b] != sum(x[b * BLOCK:(b + 1) * BLOCK]))
    dx.free(); dout.free()
    return bad


def run_multi_kernel(kernels, n, rng):
    """multi_kernel.py：第一阶段 scale，第二阶段 add 与 relu（读写不同的缓冲区）。"""
    x, y = random_values(n, rng), random_values(n, rng)
    alpha = rng.randint(-7, 7)
    dx, dy = to_device(x), to_device(y)
    dtmp, dout1, dout2 = to_device(padded(n, rng)), to_device(padded(n, rng)), to_device(padded(n, rng))
    launch(kernels["scale_kernel"], (dx, dtmp, alpha), n)
    launch(kernels["add_kernel"], (dtmp, dy, dout1), n)
    launch(kernels["relu_kernel"], (dx, dout2), n)
    out1, out2 = from_device(dout1), from_device(dout2)
    bad = sum(1 for i in range(n) if out1[i] != x[i] * alpha + y[i])
    bad += sum(1 for i in range(n) if out2[i] != max(x[i], 0))
    bad += sum(1 for i in range(n, n + PAD) for out in (out1, out2) if out[i] != SENTINEL)
    for dev in (dx, dy, dtmp, dout1, dout2):
        dev.free()
    return bad


def run_maxpool1d(kernel, n, rng):
    """窗口为 4 的一维最大池化：out[i] = max(x[i .. i+3])。"""
    x = random_values(n + 3, rng)
    dx, dout = to_device(x), to_device(padded(n, rng))
    kernel[(triton.cdiv(n, 4),)](dx, dout, n, BLOCK=4)
    check(cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
    out = from_device(dout)
    bad = sum(1 for i in range(n) if out[i] != max(x[i:i + 4]))
    bad += sum(1 for i in range(n, n + PAD) if out[i] != SENTINEL)
    dx.free(); dout.free()
    return bad


def launch2d(kernel, args, M, N):
    kernel[(triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))](
        *args, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, STRIDE=STRIDE)
    check(cudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")


def matrix(rng):
    """32x32 的缓冲区，行跨度 32。"""
    return random_values(STRIDE * STRIDE, rng)


def count_bad(out, expected):
    return sum(1 for a, b in zip(out, expected) if a != b)


def run_add2d(kernel, shape, rng):
    M, N = shape
    x, y = matrix(rng), matrix(rng)
    dx, dy, dout = to_device(x), to_device(y), to_device([SENTINEL] * (STRIDE * STRIDE))
    launch2d(kernel, (dx, dy, dout), M, N)
    out = from_device(dout)
    expected = [x[i] + y[i] if i // STRIDE < M and i % STRIDE < N else SENTINEL
                for i in range(STRIDE * STRIDE)]
    dx.free(); dy.free(); dout.free()
    return count_bad(out, expected)


def run_transpose(kernel, shape, rng):
    M, N = shape
    x = matrix(rng)
    dx, dout = to_device(x), to_device([SENTINEL] * (STRIDE * STRIDE))
    launch2d(kernel, (dx, dout), M, N)
    out = from_device(dout)
    expected = [SENTINEL] * (STRIDE * STRIDE)
    for m in range(M):
        for n in range(N):
            expected[n * STRIDE + m] = x[m * STRIDE + n]
    dx.free(); dout.free()
    return count_bad(out, expected)


def missing_elements(shape):
    """add2d_bug 的漏写量：列方向的程序只覆盖 [0, 程序数 + 块长 - 1)，之后的列没人写。"""
    M, N = shape
    return M * max(0, N - (triton.cdiv(N, BLOCK_N) + BLOCK_N - 1))


VECTOR = [(str(n), n) for n in SIZES]
MATRIX = [(f"{m}x{n}", (m, n)) for m, n in SHAPES]
CASES = [
    ("vector_add", "add_kernel", run_vector_add, "一致", VECTOR),
    ("vector_add_ovf", "add_kernel", run_vector_add, "一致", VECTOR),
    ("vector_add_bug", "add_kernel", run_vector_add, "不一致", VECTOR),
    ("scale", "scale_kernel", run_scale, "一致", VECTOR),
    ("relu", "relu_kernel", run_relu, "一致", VECTOR),
    ("inplace_add", "inplace_add_kernel", run_inplace_add, "一致", VECTOR),
    ("divmod", "divmod_kernel", run_divmod, "一致", VECTOR),
    ("oob", "oob_kernel", run_oob, "越界", VECTOR),
    ("add2d", "add2d_kernel", run_add2d, "一致", MATRIX),
    ("transpose", "transpose_kernel", run_transpose, "一致", MATRIX),
    ("add2d_bug", "add2d_kernel", run_add2d, "漏写", MATRIX),
    ("gather", "gather_kernel", run_gather, "一致", VECTOR),
    ("scatter_add", "scatter_add_kernel", run_scatter_add, "丢更新", VECTOR),
    ("maxpool1d", "maxpool1d_kernel", run_maxpool1d, "一致", VECTOR),
    ("atomic_scatter_add", "atomic_scatter_add_kernel", run_scatter_add, "一致", VECTOR),
    ("loop_store", "window_sum_kernel", run_window_sum, "一致", VECTOR),
    ("tile_max", "tile_max_kernel", run_tile_max, "一致", [("16", 16), ("32", 32)]),
    ("clamp", "clamp_kernel", run_clamp, "一致", VECTOR),
    ("add_f32", "add_f32_kernel", run_add_f32, "一致", VECTOR),
    ("relu_f32", "relu_f32_kernel", run_relu_f32, "一致", VECTOR),
    ("row_sum", "row_sum_kernel", run_row_sum, "一致", [("16", 16), ("32", 32)]),
    ("blocksum", "blocksum_kernel", run_blocksum, "一致",
     [("0", 0), ("128", 128), ("256", 256), ("1024", 1024)]),
]


MULTI_CASES = [("multi_kernel", run_multi_kernel, "一致")]


def load_kernels(module_name):
    """模块里所有 @triton.jit 内核，按名字索引。"""
    import ast
    path = EXAMPLES / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"triton_example_{module_name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {n.name: getattr(module, n.name) for n in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(n, ast.FunctionDef)}


def main():
    target = triton.runtime.driver.active.get_current_target()
    # Triton 3.0 返回 (backend, arch, warp_size) 元组，新版本返回带属性的对象
    backend, arch = (target.backend, target.arch) if hasattr(target, "backend") else (target[0], target[1])
    print(f"GPU: {backend} {arch}，triton {triton.__version__}，BLOCK_SIZE={BLOCK}")
    rng = random.Random(20261208)
    failed = 0
    print(f"{'内核':<18}{'n':>6}{'结果':>8}  期望")
    total = 0
    for module_name, kernel_name, runner, expect, inputs in CASES:
        kernel = load_kernel(module_name, kernel_name)
        for label, n in inputs:
            value = runner(kernel, n, rng)
            if expect == "一致":
                ok = value == 0
                shown = f"{value} 处不符"
            elif expect == "不一致":
                # n = 0 时没有任何元素可比，错误不会显现
                ok = (value > 0) if n > 0 else (value == 0)
                shown = f"{value} 处不符"
            elif expect == "丢更新":
                # 下标互不相同时与顺序参考一致；有重复下标时同一 warp 里先读后写，必丢更新
                ok = (value > 0) if scatter_add_collides(kernel, n, random.Random(n)) else (value == 0)
                shown = f"{value} 处不符"
            elif expect == "漏写":
                expected = missing_elements(n)
                ok = value == expected
                shown = f"{value} 处不符（应为 {expected}）"
            else:
                # 只有启动了的程序才会越界：n = 0 时网格为 0；n 是块大小整数倍时没有越界 lane
                overflows = n > 0 and n % BLOCK != 0
                ok = (value > 0) if overflows else (value == 0)
                shown = f"改写 {value} 个哨兵"
            total += 1
            failed += 0 if ok else 1
            print(f"{module_name:<18}{label:>6}{shown:>22}  {expect} {'OK' if ok else '不符期望'}")
    for module_name, runner, expect in MULTI_CASES:
        kernels = load_kernels(module_name)
        for label, n in VECTOR:
            value = runner(kernels, n, rng)
            ok = value == 0
            total += 1
            failed += 0 if ok else 1
            print(f"{module_name:<18}{label:>6}{f'{value} 处不符':>22}  {expect} {'OK' if ok else '不符期望'}")
    print(f"\n共 {total} 组，{failed} 组不符期望")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
