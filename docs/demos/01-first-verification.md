# 演示 1：第一次验证

## 一个正确的内核

`examples/triton/vector_add.py` 是带规约的向量加法内核。规约写在内核的 docstring 里：

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: y_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr y_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(y_ptr, offsets)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = x + y
    tl.store(out_ptr + offsets, out, mask=mask)
```

验证它：

```bash
uv run boogiefv --triton examples/triton/vector_add.py
```

```
[PASS]    VC1（entry，第 17 行）[add_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）
[PASS]    VC2（entry，第 23 行）[add_kernel_disjoint_1] 数据竞争检查（写–写）：第 23 行写 out_ptr 与 第 23 行写 out_ptr 在不同的 lane 之间无序，地址必须不同
[PASS]    VC3（entry，第 23 行）[add_kernel_cover_1] 覆盖性检查：out_ptr 的每个地址都被某个 lane 写到
[PASS]    VC4（entry，第 20 行）[add_kernel_indep_1_1] 数据竞争检查（读–写）：第 20 行读 x_ptr 与 第 23 行写 out_ptr 在不同的 lane 之间无序，地址必须不同
[PASS]    VC5（entry，第 21 行）[add_kernel_indep_2_1] 数据竞争检查（读–写）：第 21 行读 y_ptr 与 第 23 行写 out_ptr 在不同的 lane 之间无序，地址必须不同

规约版本: sha256:5bbfd05b…
源码版本: sha256:f5a61963…
规约锁定: 未锁定（没有 lock 文件）
结论: PASS —— 所有验证条件恒真，程序满足规约（部分正确性）。
```

每一行是一条验证条件，“第 N 行”是内核源码的行号：

| 验证条件 | 检查什么 |
|---|---|
| `add_kernel_lane` | 内核体本身：每个（程序号, lane）算出的 `out` 满足后条件，访存不越界 |
| `add_kernel_disjoint_1` | 写–写不重叠：不同 lane 的 `tl.store` 写的地址互不相同 |
| `add_kernel_cover_1` | 覆盖性：`out_ptr` 的每个地址都被某个 lane 写到 |
| `add_kernel_indep_1_1`、`indep_2_1` | 读写独立：别的 lane 写 `out_ptr` 不会命中本 lane 读的 `x_ptr` / `y_ptr` |

后三类是验证器自己加的旁条件，不需要人写。

## 一个写错的内核

`vector_add_bug.py` 只把 `out = x + y` 改成了 `out = x - y`，规约没动：

```bash
uv run boogiefv --triton examples/triton/vector_add_bug.py
```

```
[FAIL]    VC1（entry，第 23 行）[add_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）
          反例: __lane0 = 0, __pid0 = 0, mem = {else 12, [-2] = 29242, [-1] = 1}, mem__old = {else 12, [-2] = 29242, [-1] = 1}, n_elements = 1, n_programs0 = 1, out_ptr = 0, x_ptr = -2, y_ptr = -1
          反例满足前条件
…
结论: FAIL —— 存在验证条件未通过；可能是实现错误或循环不变式不足，拒收。
```

反例是一组具体的输入：`n_elements = 1`，`x_ptr = -2` 处的值是 29242，`y_ptr = -1` 处的值是 1。内核算出 29241，规约要求 29243。“反例满足前条件”说明这组输入确实满足 `assumes`，不是从入口到不了的状态。

退出码是 1。0 是通过，1 是有反例，2 是 unknown 或输入错误，3 是规约锁定被破坏。

## 一个越界的内核

`oob.py` 的 `tl.load` 少了 `mask=mask`。`n_elements = 0` 时仍有一个程序在跑，它的 lane 全都读到缓冲区之外：

```
[FAIL]    VC1（assert，第 18 行）[oob_kernel_lane] 访存越界：x_ptr 的下标不在 size 声明的范围内
          反例: __lane0 = 0, __pid0 = 0, mem = {else 9, [0] = 10}, mem__old = {else 9, [0] = 10}, n_elements = 0, n_programs0 = 1, out_ptr = 1, x_ptr = 0
```

## 给程序看的输出

加 `--json`，标准输出只有一个 JSON 对象：结论、每条验证条件的状态和反例、规约版本、信任边界（`notes`）、规约空洞警告（`warnings`）。agent 闭环和 dsh 插件用的就是它。

```bash
uv run boogiefv --json --triton examples/triton/vector_add_bug.py
```

## 接下来

- 规约行怎么写、怎么锁定：[演示 2](02-spec-and-lock.md)
- 全部 Triton 例子：`examples/triton/`（31 个验证通过，8 个故意写错的被拒收）
