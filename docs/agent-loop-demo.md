# agent 修复闭环演示

两个演示里的“agent”都是本次会话中的 Claude：根据验证反馈手写补丁，再用 `ScriptedAgent` 注入 `run_loop`。规约先由人确认并 `lock`。

## 演示 1：实现写错，规约正确

规约 hash：`sha256:e1c5b1aee8a5b477371948939e4a5e86f01c3ad7c61d06fe4955149f238be689`

第 0 轮验证失败，反馈（数组变量已略去）：

```json
{
  "status": "FAIL",
  "spec_version": "sha256:e1c5b1aee8a5b477371948939e4a5e86f01c3ad7c61d06fe4955149f238be689",
  "spec_locked": true,
  "failed": [
    {
      "vc_kind": "entry",
      "description": "[add_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 12,
      "status": "invalid",
      "counterexample": {
        "__lane": 0,
        "__pid": 0,
        "n_elements": 1,
        "n_programs": 1,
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
    "lane 长度取具体值 128；覆盖性是在这个块大小下证明的。",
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

规约 hash：`sha256:4296f305b4bb90f00963609ac57bc8347e73a715f0f23c731c66d9246cf12659`。原内核没有 mask，尾部 lane 越界，第 0 轮被越界 `assert` 拒收。

agent 加上 mask 之后仍然失败：后条件要求所有 lane 都满足 `out == x`，但掩码为假的 lane 根本不写。反馈（数组变量已略去）：

```json
{
  "status": "FAIL",
  "spec_version": "sha256:4296f305b4bb90f00963609ac57bc8347e73a715f0f23c731c66d9246cf12659",
  "spec_locked": true,
  "failed": [
    {
      "vc_kind": "entry",
      "description": "[oob_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）",
      "line": 11,
      "status": "invalid",
      "counterexample": {
        "__lane": 0,
        "__pid": 0,
        "n_elements": 0,
        "n_programs": 1,
        "out_ptr": 0,
        "x_ptr": 0
      },
      "precondition_satisfied": true,
      "reason": null
    }
  ],
  "notes": [
    "不同指针参数指向互不重叠的内存：未验证，作为启动假设。",
    "lane 长度取具体值 128；覆盖性是在这个块大小下证明的。",
    "Triton 编译器与本前端的语义模型之间是独立信任边界：这里验证的是模型，不是编译后的 PTX。"
  ]
}
```

反例里 `n_elements = 0`、`__lane = 0`：这个 lane 不该写，所以后条件不成立。正确做法是改规约，而这必须由人来做。

人工把后条件改成 `not mask or read(out_ptr, offsets) == read(x_ptr, offsets)` 并重新 lock（新 hash `sha256:9c8b0a7a8e94d4d2b3f172387a0937dc03ab75b56150e2d613e284a0bc8fb5c5`）之后：PASS。
