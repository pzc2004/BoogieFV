# 演示 3：并发——barrier、标志、锁

## barrier：同一个程序里的 lane 同步

`examples/triton/two_phase.py` 分两段：第一段每个 lane 把 `x` 写进 `s_ptr` 的自己那一格，`tl.debug_barrier()` 等同一个程序里的 lane 都写完，第二段读右边邻居那一格。`two_phase_bug.py` 少了 `tl.debug_barrier()`：

```bash
uv run boogiefv --triton examples/triton/two_phase_bug.py
```

```
[FAIL]    VC1（entry，第 23 行）[two_phase_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）
          反例: __lane0 = 0, __pid0 = 0, mem = {else 15, [-4] = 16, [-3] = 17, [1] = 20}, …, n_elements = 4, n_programs0 = 1, out_ptr = 4, s_ptr = …
          反例满足前条件
…
[FAIL]    VC10（entry，第 25 行）[two_phase_kernel_indep_2_1] 数据竞争检查（读–写）：第 25 行读 s_ptr 与 第 23 行写 s_ptr 在不同的 lane 之间无序，地址必须不同
          反例: __lane0_1 = 2, __lane0_2 = 3, __pid0_1 = 0, __pid0_2 = 0, n_elements = 4, n_programs0 = 1, out_ptr = 4, s_ptr = 0, x_ptr = -4
          反例满足前条件
```

两条失败说的是一回事：第 25 行读的是邻居在第 23 行写的那一格，中间没有 barrier，两者之间没有先后。反例给出具体的一对 lane：`_1` 是读的 lane 2，`_2` 是写的 lane 3。

`tl.debug_barrier()` 只同步同一个程序（block）里的 lane。跨程序的数据传递要拆成多个内核，用文件开头的 `launch:` 声明先后。

## 标志：自旋等待与死锁检查

`while tl.load(标志 + 偏移) == 常量: pass` 是自旋等待，`tl.store(标志 + 偏移, 整数常量)` 是置位。验证器为每个等待的 lane 证明：有一个排名更小的 lane 先把它等的地址置成能退出等待的值，或者入口时标志已经能退出等待。

`examples/triton/flag_chain.py`：程序 p 等程序 p-1 的标志，程序 0 不用等。12 条验证条件全过。

`flag_chain_cycle.py` 改成等下一个程序的标志，最后一个等第一个，等待关系成环：

```bash
uv run boogiefv --triton examples/triton/flag_chain_cycle.py
```

```
[FAIL]    VC11（entry，第 23 行）[flag_chain_kernel_wait_1] 死锁检查：第 23 行等待 flag_ptr 的 lane 有一个排名更小的 lane 先把它等的地址置成能退出等待的值（没有就永远等不到）
          反例: __lane0 = 0, __pid0 = 0, flag_ptr = -64, mem__old = {else 0}, n_elements = 0, n_programs0 = 2, out_ptr = 1, x_ptr = 0
          反例满足前条件
```

`flag_nobody.py` 等一个内核里没人写的标志，同样过不了死锁检查。

## 通过标志传数据

`flag_publish.py`：每个程序把自己的结果写进 `data_ptr` 并置位，后一个程序等它的标志再读那一段。`release:` 行说明置位之前本 lane 写的内容满足什么：

```
release: not mask or read(data_ptr, offsets) == read(x_ptr, offsets) * 2
```

等待之后这个事实对等待方成立，后一个程序的 `ensures` 才证得出来（35 条验证条件全过）。这时置位要写成 `tl.atomic_xchg(标志, 值, sem="release")`，等待要写成带 `sem="acquire"` 的原子读，入口时标志还没被置位用 `requires:` 给。

没有 `release:` 行时，等待可能在入口时就退出，等待之后读别的 lane 写过的地址按无序处理，要证地址不同。

## 锁

`locks: <指针>` 声明一把锁，互斥由人保证；验证器检查用法（获取和释放成对、临界区里不再等待、锁指针只用于获取和释放）。`lock_invariant:` 是锁保护的数据的不变式：入口时成立，每次获取锁时受保护的数据换成任意满足它的状态，释放之前断言它。

`docs/demos/kernels/lock_ok.py`：临界区里 `a` 减一、`b` 加一，和保持 100。

```bash
uv run boogiefv --triton docs/demos/kernels/lock_ok.py
```

```
[PASS]    VC1（entry，第 20 行）[transfer_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）
[PASS]    VC2（entry，第 27 行）[transfer_kernel_cover_1] 覆盖性检查：a_ptr 的每个地址都被某个 lane 写到
[PASS]    VC3（entry，第 28 行）[transfer_kernel_cover_2] 覆盖性检查：b_ptr 的每个地址都被某个 lane 写到
结论: PASS —— 所有验证条件恒真，程序满足规约（部分正确性）。
```

`lock_bad.py` 把 `b + 1` 写成 `b + 2`：

```
[FAIL]    VC1（assert，第 29 行）[transfer_kernel_lane] 锁不变式不成立：第 29 行释放锁之前 lock_invariant: 不成立
          反例: __lane0 = 0, __lockmem = {else 11, [-1] = -1042, [0] = 1142}, __pid0 = 0, a_ptr = -1, b_ptr = 0, lock_ptr = 1, …
          反例满足前条件
```

反例里的 `__lockmem` 是“上一个持锁者留下的、满足不变式的任意状态”：`a = -1042`，`b = 1142`，和是 100。临界区执行完变成 `(-1043, 1144)`，和是 101。失败定位到释放锁的那一行（第 29 行）。

## 接下来

多 GPU：[演示 4](04-multi-gpu.md)。
