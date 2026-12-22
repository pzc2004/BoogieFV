# 演示 2：写规约、锁定规约

## 规约行速查

规约写在内核的 docstring 里，以 `triton-fv` 开头，每行一个键：

| 行 | 意思 |
|---|---|
| `const: BLOCK = 128` | constexpr 参数取这个值（覆盖性证明需要具体块长） |
| `size: x_ptr = n_elements` | 缓冲区长度；每次访存的下标要落在 `[x_ptr, x_ptr + n_elements)` 内 |
| `disjoint: x_ptr out_ptr` | 这两个缓冲区不重叠。这是人给的前提，验证器假定它成立 |
| `assumes: n_elements >= 0` | 前提。验证器假定它成立，不去证明 |
| `requires: …` | 入口处要求。可以引用第一次读内存之前定义的内核变量 |
| `ensures: …` | 结束时保证。`read(p, off)` 读此刻的内存，`old_read(p, off)` 读入口时的内存 |
| `invariant: …` | 循环不变式。证明提示，不进规约 hash |
| `decreases: …` | 终止度量。证明提示，不进规约 hash |
| `overflow: int32` | 整数运算按 int32 检查溢出 |
| `dtype: x_ptr = f32` | 指针的元素类型（缺省 int） |
| `covers:` / `tiles:` | 二维内核的输出地址空间 |
| `barrier:` | 每个 `tl.debug_barrier()` 一行：这一段结束时内存满足什么 |
| `release:` | 每处标志置位一行：置位之前本 lane 写的内容满足什么 |
| `locks:` / `lock_invariant:` | 互斥锁与它保护的数据的不变式 |

多个内核的文件，在文件开头的 docstring 里写 `launch:`（启动顺序）、`alias:`（两个指针参数是同一块缓冲区）、文件级 `disjoint:`；多 GPU 的文件还写 `ranks:`、`collective:`、`symmetric:`。

规约里可以用的东西：`read` / `old_read`、参数与内核变量、算术与比较、`not mask or …` 这样的逐 lane 写法、`all(条件 for i in range(a, b))` 形式的有界量词、`sum(p, a, b)`、`isfinite` / `isnan` / `samebits`（f32）。

## 锁定

人确认规约无误后锁定。锁定的是规约的 hash，只覆盖对外规约行和参数签名；内核体、`invariant:`、`decreases:` 不在内，改排版也不算改规约。

```bash
cp examples/triton/vector_add.py /tmp/k.py
uv run boogiefv lock --triton /tmp/k.py
```

```
已锁定规约 sha256:5bbfd05b…
lock 文件: /tmp/k.py.lock.json
```

之后每次验证都先核对：

```bash
uv run boogiefv --triton /tmp/k.py
```

```
…
规约锁定: 已锁定，与 lock 文件一致
结论: PASS —— 所有验证条件恒真，程序满足规约（部分正确性）。
```

把 `ensures` 里的 `+` 改成 `-`（只改规约，不改实现）：

```
规约锁定被破坏: 规约已被修改：lock 记录 sha256:5bbfd05b…，当前 sha256:049a1d36…
规约只能由人修改；请人工复核后重新 lock。
```

退出码是 3，不做验证。改内核体不受影响：把 `out = x + y` 改成别的写法，只要仍然满足锁定的规约，验证照常进行。

## agent 修复闭环

`boogiefv.agent_loop` 把“验证 → 反馈 → 改实现 → 再验证”串起来。改动规约的补丁直接退回，源文件不动；全部通过才写回。三个演示见 [docs/agent-loop-demo.md](../agent-loop-demo.md)。

```bash
uv run boogiefv lock --triton examples/triton/vector_add_bug.py   # 闭环要求目标文件已有 lock
uv run python -m boogiefv.agent_loop --triton examples/triton/vector_add_bug.py
```

## 接下来

并发结构（barrier、标志、锁）怎么写：[演示 3](03-concurrency.md)。
