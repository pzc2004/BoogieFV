# NCCL 与内核并发的数据竞争：旁路流上一个长时间循环写的内核，默认流上同时 all_reduce（需要 4 张卡）。
# 用法：python nccl_race.py
"""NCCL 数据竞争：旁路流上一个长时间循环写的内核，默认流上同时 all_reduce。

spinner 在循环里把计数 k 写进 buf，直到 iters；通信读到的是读那一刻的 k（每个 rank 各不相同）。
对照：先让默认流等旁路流再通信，结果固定为 4 * (iters - 1)。
"""
import datetime
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import triton
import triton.language as tl

ITERS = 20_000_000


@triton.jit
def spinner(buf_ptr, iters, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    k = 0
    while k < iters:
        tl.store(buf_ptr + offs, k)
        k += 1


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def worker(rank, world, port):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=60))
    dev = f"cuda:{rank}"
    buf = torch.ones(4, dtype=torch.int32, device=dev)
    side = torch.cuda.Stream()
    for mode in ("race", "synced"):
        results = []
        for _ in range(5):
            buf.fill_(1)
            torch.cuda.synchronize()
            with torch.cuda.stream(side):
                spinner[(1,)](buf, ITERS, BLOCK=4)
            if mode == "synced":
                torch.cuda.current_stream().wait_stream(side)
            dist.all_reduce(buf)            # 默认流上通信；race 时不等 side
            out = buf.clone()               # 通信的结果，在默认流上取
            torch.cuda.synchronize()
            results.append(int(out[0].item()))
        if rank == 0:
            print(f"{mode:7s} {results}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(4, free_port()), nprocs=4, join=True)
