# 演示 5：交付闸门

DeepSeek Harness（dsh）的插件 `tools/dsh/` 把验证器接进 agent loop，并强制一道闸门：

> 规约没经人确认并锁定，就不验证；验证不通过，就不能交付；始终过不去，就停下来等人。

## 状态与入口

| 状态 | 含义 | 怎么进入 |
|---|---|---|
| `draft` | 规约没锁定 | 初始；人解锁；规约行被改过 |
| `locked` | 人已确认规约，模型可以改内核体 | `/boogiefv-lock` |
| `verified` | 最近一次验证通过 | `boogiefv_verify` 得到 PASS |
| `delivered` | 已交付 | `boogiefv_deliver`（自己重验一遍，是 PASS 才置位） |
| `stopped` | 停下来等人 | `boogiefv_stop`；锁定后连续失败达到上限 |

模型只能调四个工具：`boogiefv_verify`、`boogiefv_deliver`、`boogiefv_stop`、`boogiefv_status`。锁定和解锁是只有人能敲的命令 `/boogiefv-lock`、`/boogiefv-unlock`。

## 一次真实的交付

下面是评估里一个 run 的真实记录（题目 `12_Matmul_with_diagonal_matrices_`，模型 `minimax-deepseek-flash`；`boogiefv_request_lock` 是实验里代替人敲 `/boogiefv-lock` 的脚本）。

模型写好 `solution.py` 和规约，第一次验证：

```
调用 boogiefv_verify {"path": "solution.py"}
  → BoogieFV：规约没有锁定，没有做验证。
    闸门状态：draft
    docstring 里的规约行（请原样给人看，每条下面附上说明；等人敲 /boogiefv-lock 锁定后再继续）：
```

没有锁就不验证，只把规约行交还给模型。锁定之后：

```
调用 boogiefv_request_lock {"path": "solution.py"}
  → 已锁定 /work/solution.py（sha256:2fc4ffe1…），状态 locked，已通知模型继续。锁定的规约行：
    const: BLOCK_M = 8
    const: BLOCK_N = 256
    dtype: a_ptr = f32
    …
调用 boogiefv_verify {"path": "solution.py"}
  → BoogieFV: FAIL（退出码 1）
    闸门状态：locked
    - [invalid] entry，第 33 行：[diag_mul_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）（分项 7/16）
```

验证没通过，状态留在 `locked`，失败次数加一。模型改的时候动了规约行：

```
调用 boogiefv_verify {"path": "solution.py"}
  → BoogieFV：规约与锁不一致（规约行被改过），已退回 draft。
    闸门状态：draft
    docstring 里的规约行被改过，与锁不一致。停下来，请人重新确认规约并 /boogiefv-lock。
```

模型重新请人锁定，然后通过、交付：

```
调用 boogiefv_request_lock {"path": "solution.py"}
  → 已锁定 /work/solution.py（sha256:03ee8824…），状态 locked，已通知模型继续。…
调用 boogiefv_verify {"path": "solution.py"}
  → BoogieFV: PASS（退出码 0）
    闸门状态：verified
调用 boogiefv_deliver {"path": "solution.py"}
  → BoogieFV：已交付（验证通过）。
    闸门状态：delivered
```

## 空洞的规约锁不上

`/boogiefv-lock` 锁定前先跑一遍验证器查规约空洞。规约在任何输入下都不成立时，验证结论是空的，所以拒绝锁定：

```
规约有空洞，没有锁定 /work/solution.py：
规约空洞（1 处，12:03:50 检查）：
  - 过程的前条件自相矛盾（任何输入都不满足它）
先把规约改对再锁定；确认要带着空洞锁定，就敲 /boogiefv-lock --force。
```

## 验证不过去时停下

规约本身可疑或反复不过，模型调 `boogiefv_stop` 写明原因，状态变成 `stopped`。停下来是粘的：再验证、再交付都离不开，只有重新锁定（或解锁）才恢复。评估里一个真实的停下原因：

```
调用 boogiefv_stop {"path": "solution.py", "reason": "锁定后的规约无法通过验证：boogiefv_verify 在默认 10s 和 30s 超时下都返回 UNKNOWN（entry 前条件推出 wp 的分项 5/6 timeout）。原因分析：ensures 用 IEEE 相等 `==` 断言输出等于含 `tl.sigmoid(...)` 的表达式；而 BoogieFV 把 tl.sigmoid 等数学函数建模为无公理的未解释函数…建议修改规约：例如把 ensures 改成 `samebits(read(out_ptr, offsets), <expr>)`…"}
  → BoogieFV：已停下来等人。原因：…
    闸门状态：stopped
```

## 模型改不动锁

锁文件 `<文件>.lock.json` 和状态文件 `<文件>.bfv-state.json` 用 bash 就能改写、删掉，所以它们只是给人看的记录：

- 插件在内存里另存一份权威的状态和“锁住的是哪个规约版本”；
- 两个文件都带本进程随机密钥的签名，密钥不落盘；
- 验证时把内存里的版本交给验证器核对（`--expect`），不读磁盘上的锁文件。

`tools/dsh/plugin.test.ts` 覆盖了三种情况：模型把状态文件改成“没失败过”、把锁文件删掉、自己写一份锁。闸门结论都不变。代价是进程重启后旧的锁要人重新确认。

## 怎么跑

安装和配置见 [tools/dsh/README.md](../../../tools/dsh/README.md)。右侧栏的“BoogieFV 闸门”面板列出每个文件的状态、当前规约和说明、规约空洞警告。

## 接下来

闭环评估：[演示 6](06-kernelbench-eval.md)。
