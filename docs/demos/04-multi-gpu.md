# 演示 4：多 GPU

三层，从粗到细：

| 层 | 验证什么 | 例子 |
|---|---|---|
| 集合通信算子当契约 | host 侧在两个内核之间调用的 NCCL 算子 | `docs/demos/kernels/coll_demo_ok.py` |
| P2P | 对称内存上的 put / get 与 signal / wait | `examples/triton/p2p_ring.py` |
| 融合算子 | 一个内核里的多轮通信与归约 | `examples/triton/p2p_ring_allreduce.py` |

## 集合通信算子当契约

文件开头的 docstring 声明 rank 数上界、算子和启动顺序：

```python
"""triton-fv
ranks: 4
collective: ar all_reduce(buf_ptr, add)
launch: fill; ar; copy
"""
```

每个 rank 按 `launch:` 跑同样的序列并调用算子。算子之后，`buf_ptr` 在每个 rank 上等于各 rank 算子前的值之和；算子之前那个内核的 `ensures` 对每个 rank 都成立，经算子带给之后的内核。`coll_demo_ok.py` 里 `fill` 把每个元素写成 1，`copy` 的后条件是 `read(out_ptr, offs) == n_ranks`：

```bash
uv run boogiefv --triton docs/demos/kernels/coll_demo_ok.py
```

```
[PASS]    VC1（entry，第 17 行）[fill_lane] 前条件推出程序的 wp（含最内层不变式入口）
…
[PASS]    VC4（entry）[copy_lane] 前条件推出程序的 wp（含最内层不变式入口）
…
结论: PASS —— 所有验证条件恒真，程序满足规约（部分正确性）。
备注: 集合通信 ar（all_reduce(buf_ptr, add)，rank 数 1 到 4）：每个 rank 按 launch: 跑同样的序列并调用它。…
```

`n_ranks` 是符号量，验证覆盖 1 到上界之间的任何 rank 数。把 `copy` 的后条件写成 `n_ranks + 1`（`coll_demo.py`）：

```
[FAIL]    VC4（entry，第 32 行）[copy_lane] 前条件推出程序的 wp（含最内层不变式入口）
          反例: __lane0 = 1, __pre = K(Int, K(Int, 1)), buf_ptr = 11797, mem = {else 1}, mem__old = {else 1}, n_ranks = 1, out_ptr = 11793
          反例满足前条件
```

算子的实现（NCCL）不在验证范围内；验证的是“算子按契约归约”这个前提下的后续内核。

真机对照（`docs/demos/gpu/collective_contract.py`，4 个 rank，NCCL `all_reduce`）：正确的版本每个 rank 的 `out` 都是 4；`copy` 多加 1 的版本是 5；最后一个 rank 不调 `all_reduce` 的版本，它自己的 `out` 保持 1，其余 rank 等到超时。

## P2P：对称内存上的环形交换

`examples/triton/p2p_ring.py`：每个 rank 把自己的数据写到右边那个 rank 的对称缓冲区，置它的标志，然后等左边那个 rank 置本 rank 的标志，再读它写过来的那一段。

```python
"""triton-fv
ranks: 4
symmetric: buf_ptr flag_ptr
launch: ring
"""
…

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
    tl.atomic_xchg(triton_dist.symm_at(flag_ptr, dst) + r, 1, sem="release", scope="sys")
    # 等左边那个 rank 置本 rank 的标志，再读它写过来的那一段
    while tl.atomic_add(flag_ptr + src, 0, sem="acquire", scope="sys") == 0:
        pass
    got = tl.load(buf_ptr + 4 + offs)
    tl.store(out_ptr + offs, got)
```

这样的内核按 rank 各翻译一份（`ring_r0_lane` … `ring_r3_lane`）：本 rank 的内存是 `mem`，别的 rank 的内存是 `__peer{j}`。

```bash
uv run boogiefv --triton examples/triton/p2p_ring.py
```

```
[PASS]    VC6（entry，第 35 行）[ring_r0_release0] release 不变式的抬升：见证 lane 在置位处的逐 lane 结论推出它写到目标 rank 的地址上成立
…
结论: PASS —— 所有验证条件恒真，程序满足规约（部分正确性）。
备注: 本内核按 rank 各翻译一份（4 个 rank）：本 rank 的内存是 mem，别的 rank 的内存是 __peer{j}。…
```

三个写错的版本：

| 版本 | 验证器的结论 |
|---|---|
| `ring_no_wait.py`：去掉等待 | FAIL：rank 0 对 rank 1 的写与 rank 1 的读之间没有隔着标志 |
| `ring_wrong_index.py`：等右边那个 rank 的标志 | FAIL：死锁检查，没有人置这个标志 |
| `ring_cycle.py`：先等后置位 | 拒收：跨 rank 等待成环 |

```
[FAIL]    VC10（entry，第 32 行）[ring_r0_peer1_indep_1] 数据竞争检查（跨 rank）：rank 0 第 32 行对 rank 1 的写与 rank 1 第 35 行的读之间没有隔着标志，地址必须不同
```

```
[FAIL]    VC7（entry，第 37 行）[ring_r0_wait_1] 死锁检查：第 37 行等待 flag_ptr 的 lane 有一个不依赖它自己的 rank 先把同一个地址置成能退出等待的值（没有就永远等不到）
```

```
解析失败: 跨 rank 等待成环：rank 0 第 36 行的等待 → rank 3 第 36 行的等待 → rank 2 第 36 行的等待 → rank 1 第 36 行的等待 → …（每个等待都等一个自己也在等的 rank 的置位）
```

## 融合算子：一个内核里的环形 all-reduce

`examples/triton/p2p_ring_allreduce.py`：3 个 rank、4 轮（头两轮 reduce-scatter，后两轮 all-gather）。每一轮 put → 置位 → 等待 → 读 → 归约，各有一行 `release:`。后条件是 all-reduce 的契约：

```
ensures: read(out_ptr, r * BLOCK + offs) == read(in_ptr, r * BLOCK + offs)
    + old_read(triton_dist.symm_at(in_ptr, src1), r * BLOCK + offs) + old_read(triton_dist.symm_at(in_ptr, src2), r * BLOCK + offs)
```

即每个 rank 的输出等于所有 rank 的输入之和。验证约半分钟，631 条验证条件全过。

## 真机对照

`docs/demos/gpu/ring_gpu.py` 用一个替身 `triton_dist`（`shim/triton_dist.py`）在多张卡上跑同一个内核：一个进程，每张卡一个线程，各 rank 的缓冲区在同一个进程里分配，`symm_at` 按 rank 选别的卡的基址。

```bash
cd docs/demos/gpu
PYTHONPATH=shim WORLD_SIZE=3 python ring_gpu.py 3
PYTHONPATH=shim WORLD_SIZE=4 python ring_gpu.py 4
```

```
world=3: 0.01s out(rank 0)=[6000, 6030, 6060, 6090, 6120, 6150, 6180, 6210, 6240, 6270, 6300, 6330] expect=[6000, 6030, …] OK
world=4: 0.02s out(rank 0)=[10000, 10040, 10080, …] expect=[10000, 10040, …] OK
```

`BUG=1` 生成 all-gather 轮多加一次输入的版本（验证器拒收的那一类错误），3 张卡上的结果与正确值不同：

```
world=3: 0.01s out(rank 0)=[7000, 7040, 7080, 7120, 6120, 6150, 6180, 6210, 10400, 10450, 10500, 10550] expect=[6000, 6030, 6060, 6090, 6120, 6150, 6180, 6210, 6240, 6270, 6300, 6330] MISMATCH
```

## 集合通信与内核并发

`docs/demos/gpu/nccl_race.py`：旁路流上一个长时间循环写的内核，默认流上同时 `all_reduce`。通信读到的是读那一刻的值，5 次结果各不相同；先让默认流等旁路流，结果固定。

```
race    [79999996, 56823, 132559, 142139, 295591]
synced  [79999996, 79999996, 79999996, 79999996, 79999996]
```

验证器对应的检查：算子与内核在同一个 `launch:` 阶段（不同的流上并发）时，内核不能访问算子写入的缓冲区。

## 接下来

交付闸门：[演示 5](05-dsh-gate.md)。
