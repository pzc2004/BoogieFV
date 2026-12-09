# agent 修复闭环演示

演示里的“agent”都是本次会话中的 Claude：根据验证反馈手写补丁，再用 `ScriptedAgent` 注入 `run_loop`。规约先由人确认并 `lock`。反馈里的数组变量（`mem_*`）已略去；行号是内核源码行号。

## 演示 1：实现写错，规约正确

规约 hash：`sha256:7eee4bc7063b7ea59643219368de23840e0767e87393aa613604eeba2b1be5bc`

第 0 轮验证失败，反馈：

```json
{
  "status": "FAIL",
  "spec_version": "sha256:7eee4bc7063b7ea59643219368de23840e0767e87393aa613604eeba2b1be5bc",
  "spec_locked": true,
  "failed": [
    {
      "vc_kind": "entry",
      "description": "[add_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 22,
      "status": "invalid",
      "counterexample": {
        "__lane0": 0,
        "__pid0": 0,
        "n_elements": 1,
        "n_programs0": 1,
        "out_ptr": 0,
        "x_ptr": 0,
        "y_ptr": 0
      },
      "precondition_satisfied": true,
      "reason": null
    }
  ],
  "notes": [
    "不同指针参数指向互不重叠的内存：未验证，作为启动假设。",
    "块大小取具体值 128；覆盖性是在这些块大小下证明的。",
    "Triton 编译器与本前端的语义模型之间是独立信任边界：这里验证的是模型，不是编译后的 PTX。"
  ]
}
```

agent 的补丁（只改实现）：

```diff
--- before
+++ after
@@ -20,3 +20,3 @@
     y = tl.load(y_ptr + offsets, mask=mask)
-    out = x - y  # 规约要求的是 x + y
+    out = x + y  # 规约要求的是 x + y
     tl.store(out_ptr + offsets, out, mask=mask)
```

轮次：FAIL → PASS。通过后才写回源文件。

## 演示 2：规约本身有问题，agent 不能改规约

规约 hash：`sha256:c2ad60b73e5b2719f4577bbc59338d0d08f7eb49582d85c3ae66a875f29bf2ab`。原内核没有 mask，尾部 lane 越界，第 0 轮被越界 `assert` 拒收：`[oob_kernel_lane] 访存越界：x_ptr 的下标不在 size 声明的范围内`（第 17 行）。

agent 的补丁：

```diff
--- before
+++ after
@@ -16,3 +16,4 @@
     offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
-    x = tl.load(x_ptr + offsets)  # 没有 mask：尾部 lane 会越界
-    tl.store(out_ptr + offsets, x)
+    mask = offsets < n_elements
+    x = tl.load(x_ptr + offsets, mask=mask)
+    tl.store(out_ptr + offsets, x, mask=mask)
```

加上 mask 之后仍然失败：后条件要求所有 lane 都满足 `out == x`，但掩码为假的 lane 根本不写。反馈：

```json
{
  "status": "FAIL",
  "spec_version": "sha256:c2ad60b73e5b2719f4577bbc59338d0d08f7eb49582d85c3ae66a875f29bf2ab",
  "spec_locked": true,
  "failed": [
    {
      "vc_kind": "entry",
      "description": "[oob_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 19,
      "status": "invalid",
      "counterexample": {
        "__lane0": 0,
        "__pid0": 0,
        "n_elements": 0,
        "n_programs0": 1,
        "out_ptr": 0,
        "x_ptr": 0
      },
      "precondition_satisfied": true,
      "reason": null
    }
  ],
  "notes": [
    "不同指针参数指向互不重叠的内存：未验证，作为启动假设。",
    "块大小取具体值 128；覆盖性是在这些块大小下证明的。",
    "Triton 编译器与本前端的语义模型之间是独立信任边界：这里验证的是模型，不是编译后的 PTX。"
  ]
}
```

反例里 `n_elements = 0`、`__lane0 = 0`：这个 lane 不该写，所以后条件不成立。正确做法是改规约，而这必须由人来做。

人工把后条件改成 `not mask or read(out_ptr, offsets) == read(x_ptr, offsets)` 并重新 lock（新 hash `sha256:4ac907f53e98f79a5d2c175ad22d5bee92637eeb5d09c23f566a100236e46ec3`）之后：PASS。

## 演示 3：逐 lane 没错，但 lane 之间互相覆盖

规约 hash：`sha256:140be0aa76c18a25b5f0b1fdb773f423fef91b2cd1f6eaab42b7537b4beef997`。内核是二维逐元素加法，列方向的偏移漏乘了块长。

逐 lane 过程（`add2d_kernel_lane`）是通过的：每个 lane 自己算的地址和值都对。失败的是两条旁条件——不重叠和覆盖性：

```json
{
  "status": "FAIL",
  "spec_version": "sha256:140be0aa76c18a25b5f0b1fdb773f423fef91b2cd1f6eaab42b7537b4beef997",
  "spec_locked": true,
  "failed": [
    {
      "vc_kind": "entry",
      "description": "[add2d_kernel_disjoint_1] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 29,
      "status": "invalid",
      "counterexample": {
        "M": 1,
        "N": 32,
        "__lane0_1": 0,
        "__lane0_2": 0,
        "__lane1_1": 0,
        "__lane1_2": 1,
        "__pid0_1": 0,
        "__pid0_2": 0,
        "__pid1_1": 31,
        "__pid1_2": 30,
        "n_programs0": 1,
        "n_programs1": 32,
        "out_ptr": 0
      },
      "precondition_satisfied": true,
      "reason": null
    },
    {
      "vc_kind": "entry",
      "description": "[add2d_kernel_cover_1] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 29,
      "status": "invalid",
      "counterexample": {
        "M": 1,
        "N": 32,
        "m": 0,
        "n": 17,
        "n_programs0": 1,
        "n_programs1": 2,
        "out_ptr": 0
      },
      "precondition_satisfied": true,
      "reason": null
    }
  ],
  "notes": [
    "不同指针参数指向互不重叠的内存：未验证，作为启动假设。",
    "块大小取具体值 16, 16；覆盖性是在这些块大小下证明的。",
    "二维内核的步长用 const: 固定；符号步长下不重叠与覆盖性是非线性约束，SMT 求解器无法判定。",
    "Triton 编译器与本前端的语义模型之间是独立信任边界：这里验证的是模型，不是编译后的 PTX。"
  ]
}
```

不重叠的反例：程序 `(0, 0)` 的 lane `(0, 1)` 和程序 `(0, 1)` 的 lane `(0, 0)` 写到同一个地址（列偏移都是 1）。覆盖性的反例：列 17 没有任何 lane 写到（两个程序只覆盖列 0–16）。

agent 的补丁：

```diff
--- before
+++ after
@@ -24,3 +24,3 @@
     offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
-    offs_n = pid_n + tl.arange(0, BLOCK_N)[None, :]  # 漏乘 BLOCK_N：相邻程序的列区间重叠
+    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
     mask = (offs_m < M) and (offs_n < N)
```

轮次：FAIL → PASS。
