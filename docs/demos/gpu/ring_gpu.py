# 环形 all-reduce 内核的真机对照（需要 torch、triton 和若干张卡；验证器的虚拟环境里没有它们）。
# 用法：cd docs/demos/gpu && PYTHONPATH=shim WORLD_SIZE=4 python ring_gpu.py 4
# BUG=1 时生成 all-gather 轮多加一次输入的错误版本（验证器会拒收它）。
"""真机对照：环形 all-reduce 内核（与 tests/test_fused.py 里生成的是同一份源码）在多张卡上跑。

一个进程、每张卡一个线程：各 rank 的 arena 在同一个进程里分配（别的卡的地址在本进程里直接可用），
四个内核同时在各自的卡上跑。rank 写进内核源码（r = 0 / 1 / …），各编译一份。
"""
import ctypes
import importlib.util
import os
import sys
import threading
import time

import torch
import triton
import triton.language as tl
import triton_dist

CUDART = ctypes.CDLL("libcudart.so")
CUDART.cudaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
CUDART.cudaDeviceEnablePeerAccess.restype = ctypes.c_int


def ring_allreduce(n, BLOCK=4, rounds=None):
    R = 2 * n - 2 if rounds is None else rounds
    names = ["r"] + [f"src{j}" for j in range(1, n)]
    body = ["    pid = tl.program_id(axis=0)", "    r = triton_dist.rank()", "    nranks = triton_dist.num_ranks()"]
    body += [f"    src{j} = (r + nranks - {j}) % nranks" for j in range(1, n)]
    body += ["    dst = (r + 1) % nranks", "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
             "    tl.store(buf_ptr + r * BLOCK + offs, tl.load(in_ptr + r * BLOCK + offs))"]
    for t in range(R):
        send, recv = names[t % n], names[(t + 1) % n]
        body += [f"    tl.store(triton_dist.symm_at(buf_ptr, dst) + {send} * BLOCK + offs,"
                 f" tl.load(buf_ptr + {send} * BLOCK + offs))",
                 f'    tl.atomic_xchg(triton_dist.symm_at(flag_ptr, dst) + r * {R} + {t}, 1, sem="release", scope="sys")',
                 f'    while tl.atomic_add(flag_ptr + src1 * {R} + {t}, 0, sem="acquire", scope="sys") == 0:',
                 "        pass",
                 f"    got{t} = tl.load(buf_ptr + {recv} * BLOCK + offs)"]
        add = f" + tl.load(in_ptr + {recv} * BLOCK + offs)" if t < n - 1 or os.environ.get("BUG") == "1" else ""
        body.append(f"    tl.store(buf_ptr + {recv} * BLOCK + offs, got{t}{add})")
    body += [f"    tl.store(out_ptr + {c} * BLOCK + offs, tl.load(buf_ptr + {c} * BLOCK + offs))" for c in names]
    # TAG 是本 rank 的 arena 基址：constexpr 参数进 Triton 的缓存键，基址变了就重新编译
    return ("@triton.jit\ndef ring_ar(in_ptr, buf_ptr, flag_ptr, out_ptr, n, BLOCK: tl.constexpr,"
            " TAG: tl.constexpr):\n" + "\n".join(body) + "\n")


def main():
    world = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else None
    BLOCK, R = 4, 2 * world - 2
    size = world * BLOCK
    arenas, bases = [], []
    for r in range(world):
        torch.cuda.set_device(r)
        a = torch.zeros(1 << 20, dtype=torch.int32, device=f"cuda:{r}")[:3 * size + R * world]
        arenas.append(a)
        bases.append(a.data_ptr())
        for p in range(world):
            if p != r:
                st = CUDART.cudaDeviceEnablePeerAccess(p, 0)
                assert st in (0, 704), (r, p, st)   # 704：已经开过
    print("bases:", [hex(b) for b in bases], flush=True)
    for r in range(world):
        arenas[r][:size].copy_((r + 1) * 1000 + torch.arange(size, device=f"cuda:{r}", dtype=torch.int32) * 10)
    torch.cuda.synchronize()
    kernels = []
    for r in range(world):
        triton_dist.set_arenas(bases, r)      # 编译这一份时把"本 rank 的基址"写进去
        src = ring_allreduce(world, rounds=rounds).replace("def ring_ar(", f"def ring_ar_r{r}(").replace(
            "r = triton_dist.rank()", f"r = {r}")
        path = f"/tmp/ring_kernel_r{r}.py"
        with open(path, "w") as f:      # Triton 的 JIT 要按文件名取源码
            f.write("import triton\nimport triton.language as tl\nimport triton_dist\n\n\n" + src)
        spec = importlib.util.spec_from_file_location(f"ring_kernel_r{r}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        kernels.append(getattr(mod, f"ring_ar_r{r}"))
        # 现在就编译（symm_at 在跟踪时读"本 rank 的基址"，各 rank 的基址不同，要逐个编译）
        kernels[-1].warmup(arenas[r][:size], arenas[r][size:2 * size], arenas[r][3 * size:],
                           arenas[r][2 * size:3 * size], 0, BLOCK=BLOCK, TAG=bases[r], grid=(1,))
        if os.environ.get("DUMP_TTIR"):
            for dev_cache in kernels[-1].cache.values():
                for k in dev_cache.values():
                    with open(f"/tmp/ttir_r{r}.mlir", "w") as f:
                        f.write(k.asm["ttir"])
    t0 = time.time()

    def launch(r):
        torch.cuda.set_device(r)
        a = arenas[r]
        kernels[r][(1,)](a[:size], a[size:2 * size], a[3 * size:], a[2 * size:3 * size], 0,
                         BLOCK=BLOCK, TAG=bases[r])

    if os.environ.get("WATCHDOG"):
        def dump():
            for r in range(world):
                a = arenas[r]
                print(f"watchdog rank {r}: in={a[:size].tolist()} buf={a[size:2*size].tolist()}"
                      f" out={a[2*size:3*size].tolist()} flag={a[3*size:].tolist()}", flush=True)
            os._exit(3)
        threading.Timer(float(os.environ["WATCHDOG"]), dump).start()
    threads = [threading.Thread(target=launch, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    torch.cuda.synchronize()
    expect = sum(arenas[r][:size].cpu() for r in range(world))
    ok = all(torch.equal(arenas[r][2 * size:3 * size].cpu(), expect) for r in range(world))
    print(f"world={world}: {time.time() - t0:.2f}s out(rank 0)={arenas[0][2 * size:3 * size].tolist()}"
          f" expect={expect.tolist()} {'OK' if ok else 'MISMATCH'}", flush=True)


main()
