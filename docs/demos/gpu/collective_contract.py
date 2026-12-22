# 集合通信契约的真机对照：4 个 rank 上 fill → NCCL all_reduce → copy（需要 4 张卡）。
# 用法：python collective_contract.py
"""第一阶段例子的真机对照：4 个 rank 上 fill → NCCL all_reduce → copy，对照契约的后条件。"""
import datetime
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import triton
import triton.language as tl


@triton.jit
def fill(buf_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(buf_ptr + offs, 1)


@triton.jit
def copy(buf_ptr, out_ptr, BLOCK: tl.constexpr, EXTRA: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    v = tl.load(buf_ptr + offs)
    tl.store(out_ptr + offs, v + EXTRA)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def worker(rank, world, port, mode):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=60))
    buf = torch.zeros(4, dtype=torch.int32, device=f"cuda:{rank}")
    out = torch.zeros(4, dtype=torch.int32, device=f"cuda:{rank}")
    fill[(1,)](buf, BLOCK=4)
    if mode != "skip" or rank != world - 1:       # skip：最后一个 rank 不调 all_reduce
        dist.all_reduce(buf)
    copy[(1,)](buf, out, BLOCK=4, EXTRA=1 if mode == "wrong" else 0)
    torch.cuda.synchronize()
    print(f"  rank {rank}: out = {out.tolist()}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    world = 4
    for mode, expect in (("right", world), ("wrong", world + 1), ("skip", None)):
        print(f"{mode}（契约：每个 rank 的 out 都是 {expect if expect else '各 rank 不同'}）", flush=True)
        mp.spawn(worker, args=(world, free_port(), mode), nprocs=world, join=True)
