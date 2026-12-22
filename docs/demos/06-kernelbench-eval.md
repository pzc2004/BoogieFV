# 演示 6：闭环评估——纯 dsh 与接入闸门两组

用 KernelBench Level 1 的原题做对照：模型自己写 Triton 内核，一组只有 dsh，一组在 dsh 里接入交付闸门（还要写规约、过验证才能交付）。正确性和加速比用 KernelBench 官方判分 `eval_kernel_against_ref(backend="triton")`。

## 怎么做的

- **题目**：16 道 Level 1 题目，输入张量不超过 2 GB（激活函数那几道输入 6.4 GB，在这台卡上判分会 OOM）。
- **两组**：提示词开头相同；闸门组多一段闸门说明，并用带 BoogieFV 插件的 profile，锁定由脚本代劳（模型调 `boogiefv_request_lock`，插件内部敲 `/boogiefv-lock`）。
- **环境**：每个 run 一个干净的容器，模型只看得到自己的目录和一张 GPU，可以运行内核、比较输出、测时间并迭代。
- **模型**：`minimax-deepseek-flash`。
- **记录**：轮数、步数、输出 token、时间、闸门状态；判分 5 次正确性试验、20 次计时。

脚本不在仓库里，在 `/data/pzc/tmp_bfv/kb_eval/`：`run_eval.py`（每个 run 一个容器）、`eval_batch.py`（官方判分）、`analyze.py`（汇总）。

## 第一批结果（每组 16 个 run，1 个种子）

| | 纯 dsh | 接入闸门 |
|---|---|---|
| 正确 / 可判分 | 8 / 15 | 7 / 15 |
| 正确内核的平均加速 | 3.39 | 3.18 |
| 平均轮数 | 1.0 | 2.2 |
| 平均耗时 | 226 秒 | 510 秒 |
| 平均输出 token | 32.6k | 66.8k |
| 闸门状态 | — | 交付 13、停下 2、超时 1 |

第 16 道（CrossEntropyLoss）两组都没法判：参考模型在这台卡的 PyTorch 上报错，与模型写的内核无关。

逐题（“对 / 错”是官方判分；加速比只对正确的内核给出）：

| 题目 | 纯 dsh | 接入闸门 |
|---|---|---|
| 1_Square_matrix_multiplication_ | 错 | 交付，错 |
| 8_Matmul_with_irregular_shapes_ | 错 | 交付，错 |
| 7_Matmul_with_small_K_dimension_ | 错 | 交付，错 |
| 9_Tall_skinny_matrix_multiplication_ | 对 0.87 | 交付，错 |
| 12_Matmul_with_diagonal_matrices_ | 对 0.95 | 交付，对 1.00 |
| 16_Matmul_with_transposed_A | 错 | 交付，错 |
| 10_3D_tensor_matrix_multiplication | 错 | 交付，错 |
| 40_LayerNorm | 对 5.94 | 超时，对 3.51 |
| 88_MinGPTNewGelu | 对 8.56 | 停下，对 8.53 |
| 95_CrossEntropyLoss | 环境错 | 交付，环境错 |
| 50_conv_standard_2D__square_input__square_kernel | 错 | 交付，错 |
| 67_conv_standard_1D | 错 | 交付，错 |
| 82_conv_depthwise_2D_square_input_square_kernel | 对 1.47 | 交付，对 1.07 |
| 42_Max_Pooling_2D | 对 2.51 | 交付，对 1.68 |
| 44_Average_Pooling_1D | 对 1.46 | 停下，对 1.25 |
| 98_KLDivLoss | 对 5.34 | 交付，对 5.21 |

## 看到了什么

**正确率没有差别。** 15 道可判分的题里两组分别对 8 道和 7 道，样本也太小（16 题、1 个种子、1 个模型）。

**两组错的是同一批矩阵乘和卷积题。** 原因是 Triton 3.0 的 `tl.dot` 默认按 TF32 计算（10 位尾数），K 大时与 float32 参考的差超过容差。把 `allow_tf32=False` 加上，同一个内核就判对了。

**闸门组“交付”不等于正确。** 交付 13 个：4 个正确，8 个错，1 个是上面那道环境错的题。验证器把 `tl.dot` 按未解释函数建模，模型写的 `ensures` 多是“输入没被改过”或“输出等于累加器”这类同义反复，所以这类错误过得了闸门。

**闸门停下或超时的三个 run，内核反而都是对的。** 一个是规约用 `==` 比较可能为 NaN 的 `tl.sigmoid`，一个是验证工具没输出，一个是跑满 900 秒还在验证。

**代价。** 闸门组平均多花一倍输出 token、两倍多时间。

## 改进后重跑

给验证器加了一条备注：`tl.dot` 没写 `allow_tf32=False` 时提醒它默认按 TF32 计算。闸门组只重跑那 7 道 `tl.dot` 题（另存为种子 1）：

| | 种子 0（没有提醒） | 种子 1（有提醒） |
|---|---|---|
| 正确 | 0 / 7 | 3 / 7 |
| 交付 | 7 | 7 |

| 题目 | 种子 1 的结果 |
|---|---|
| 1_Square_matrix_multiplication_ | 对 0.27 |
| 8_Matmul_with_irregular_shapes_ | 对 0.29 |
| 10_3D_tensor_matrix_multiplication | 对 0.26 |
| 7_Matmul_with_small_K_dimension_ | 错 |
| 16_Matmul_with_transposed_A | 错 |
| 50_conv_standard_2D__square_input__square_kernel | 错 |
| 67_conv_standard_1D | 错 |

关掉 TF32 之后这三个内核比 cuBLAS 的 float32 参考慢（0.26–0.29 倍），换来的是判对。

## 这次为什么测不出闸门的价值

- 两组都能在 GPU 上运行内核并迭代，纯 dsh 组自己就能把越界、掩码这类错误测出来。
- 题目以 `tl.dot` 为主，正是验证器管不到的地方。
- 锁定是脚本盲锁：规约写坏了没人改，模型只能停下。

## 接下来可以做什么

- 加种子，把两组的差别估准。
- 换成不依赖 `tl.dot` 的题，以掩码、越界、竞争类错误为主。
- 做一组“两组都不能在 GPU 上运行内核”的对照，这时闸门的静态反馈是唯一反馈。
