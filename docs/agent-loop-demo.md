# agent 修复闭环演示

演示里的“agent”都是本次会话中的 minimax m4：根据验证反馈手写补丁，再用 `ScriptedAgent` 注入 `run_loop`。规约先由人确认并 `lock`。反馈里的数组变量（`mem_*`）已略去；行号是内核源码行号。

## 演示 1：实现写错，规约正确

规约 hash：`sha256:7c9549e3ca0ebf26a79e96d081a3d057e745a49f078c14bd9f802e99a8a8c666`

第 0 轮验证失败，反馈：

```json
{
  "status": "FAIL",
  "spec_version": "sha256:7c9549e3ca0ebf26a79e96d081a3d057e745a49f078c14bd9f802e99a8a8c666",
  "spec_locked": true,
  "failed": [
    {
      "vc_kind": "entry",
      "description": "[add_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 23,
      "status": "invalid",
      "counterexample": {
        "__lane0": 0,
        "__pid0": 0,
        "mem": {
          "else": 12,
          "-2": 28100,
          "-1": 1
        },
        "n_elements": 1,
        "n_programs0": 1,
        "out_ptr": 0,
        "x_ptr": -2,
        "y_ptr": -1
      },
      "precondition_satisfied": true,
      "reason": null
    }
  ],
  "notes": [
    "disjoint: 声明的指针对（x_ptr 与 y_ptr、x_ptr 与 out_ptr、y_ptr 与 out_ptr）区间不重叠，这是人给的前提；其余指针对按可能重叠处理，跨指针的读写独立与写写不重叠由旁条件证明。",
    "块大小取具体值 128；覆盖性是在这些块大小下证明的。",
    "Triton 编译器与本前端的语义模型之间是独立信任边界：这里验证的是模型，不是编译后的 PTX。"
  ]
}
```

agent 的补丁（只改实现）：

```diff
--- before
+++ after
@@ -21,3 +21,3 @@
     y = tl.load(y_ptr + offsets, mask=mask)
-    out = x - y  # 规约要求的是 x + y
+    out = x + y  # 规约要求的是 x + y
     tl.store(out_ptr + offsets, out, mask=mask)
```

轮次：FAIL → PASS。通过后才写回源文件。

## 演示 2：规约本身有问题，agent 不能改规约

规约 hash：`sha256:53a5c3e5e1ea29ca4278fb53e49f4d30735b84acb71d911778f36678b38e9fa1`。原内核没有 mask，尾部 lane 越界，第 0 轮被越界 `assert` 拒收：`[oob_kernel_lane] 访存越界：x_ptr 的下标不在 size 声明的范围内`（第 18 行）。

agent 的补丁：

```diff
--- before
+++ after
@@ -17,3 +17,4 @@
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
  "spec_version": "sha256:53a5c3e5e1ea29ca4278fb53e49f4d30735b84acb71d911778f36678b38e9fa1",
  "spec_locked": true,
  "failed": [
    {
      "vc_kind": "entry",
      "description": "[oob_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 20,
      "status": "invalid",
      "counterexample": {
        "__lane0": 0,
        "__pid0": 0,
        "mem": {
          "else": 9,
          "-1": 12,
          "0": 13
        },
        "n_elements": 0,
        "n_programs0": 1,
        "out_ptr": -1,
        "x_ptr": 0
      },
      "precondition_satisfied": true,
      "reason": null
    }
  ],
  "notes": [
    "disjoint: 声明的指针对（x_ptr 与 out_ptr）区间不重叠，这是人给的前提；其余指针对按可能重叠处理，跨指针的读写独立与写写不重叠由旁条件证明。",
    "块大小取具体值 128；覆盖性是在这些块大小下证明的。",
    "Triton 编译器与本前端的语义模型之间是独立信任边界：这里验证的是模型，不是编译后的 PTX。"
  ]
}
```

反例里 `n_elements = 0`、`__lane0 = 0`：这个 lane 不该写，所以后条件不成立。正确做法是改规约，而这必须由人来做。

人工把后条件改成 `not mask or read(out_ptr, offsets) == read(x_ptr, offsets)` 并重新 lock（新 hash `sha256:7d79d25665aa167aa2988f34dfbd48db5312b5977770652445c24f64aa60a071`）之后：PASS。

## 演示 3：逐 lane 没错，但 lane 之间互相覆盖

规约 hash：`sha256:7a9acbeb190b14cebfe3e8f302ccfdac3dc6da1688951270c8011a90e6eff976`。内核是二维逐元素加法，列方向的偏移漏乘了块长。

逐 lane 过程（`add2d_kernel_lane`）是通过的：每个 lane 自己算的地址和值都对。失败的是两条旁条件——不重叠和覆盖性：

```json
{
  "status": "FAIL",
  "spec_version": "sha256:7a9acbeb190b14cebfe3e8f302ccfdac3dc6da1688951270c8011a90e6eff976",
  "spec_locked": true,
  "failed": [
    {
      "vc_kind": "entry",
      "description": "[add2d_kernel_disjoint_1] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 30,
      "status": "invalid",
      "counterexample": {
        "M": 16,
        "N": 32,
        "__lane0_1": 15,
        "__lane0_2": 15,
        "__lane1_1": 1,
        "__lane1_2": 0,
        "__pid0_1": 0,
        "__pid0_2": 0,
        "__pid1_1": 30,
        "__pid1_2": 31,
        "n_programs0": 1,
        "n_programs1": 32,
        "out_ptr": -1024,
        "x_ptr": -2048,
        "y_ptr": 0
      },
      "precondition_satisfied": true,
      "reason": null
    },
    {
      "vc_kind": "entry",
      "description": "[add2d_kernel_cover_1] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 30,
      "status": "invalid",
      "counterexample": {
        "M": 1,
        "N": 18,
        "m": 0,
        "n": 17,
        "n_programs0": 1,
        "n_programs1": 2,
        "out_ptr": 1024,
        "x_ptr": -1024,
        "y_ptr": 0
      },
      "precondition_satisfied": true,
      "reason": null
    }
  ],
  "notes": [
    "disjoint: 声明的指针对（x_ptr 与 y_ptr、x_ptr 与 out_ptr、y_ptr 与 out_ptr）区间不重叠，这是人给的前提；其余指针对按可能重叠处理，跨指针的读写独立与写写不重叠由旁条件证明。",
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
@@ -25,3 +25,3 @@
     offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
-    offs_n = pid_n + tl.arange(0, BLOCK_N)[None, :]  # 漏乘 BLOCK_N：相邻程序的列区间重叠
+    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
     mask = (offs_m < M) and (offs_n < N)
```

轮次：FAIL → PASS。
