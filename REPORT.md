# BoogieFV 项目报告

**基于 SMT 求解器与自研 Boogie++ 语言的代码形式化检验工具，支持 Coding Agent 修复闭环**

北京大学软件分析技术（Software Analysis）课程自选项目（2026 秋）
潘致辰 · 2300011090

## 1. 摘要

BoogieFV 是一个给 coding agent 用的形式化验证门禁：人只确认"什么算正确"（对外规约），agent 负责写和改实现，工具判定实现是否满足规约，并把失败以结构化 JSON 反馈给 agent；规约一经锁定，agent 无权修改。

项目包含四部分：

1. **核心验证器**：自研 Boogie++ 子集（过程、前后条件、循环不变式、map/数组、`forall`/`exists`）→ 声明与类型检查 → 最弱前置条件（wp）→ 验证条件（VC）→ SMT-LIB → Z3。
2. **Triton 子集前端**：把 `@triton.jit` 内核按"逐 lane 符号化"降级成标量 Boogie++ 程序，并自动生成不重叠、覆盖性、读写独立、frame 四类旁条件。
3. **规约锁定**：hash 只覆盖对外规约，实现改动不影响；人工确认后写入 lock 文件，之后任何改动规约的尝试都被拒收。
4. **agent 修复闭环**：验证 → 结构化反馈 → agent 交补丁 → 核对规约 hash → 再验证；只有通过才写回源文件。

评估结果：65 个单元测试全部通过；6 个示例内核中 4 个验证通过，2 个故意写错的被拒收且反例正确；在 RTX A6000 上做的 36 组 GPU 对照全部符合期望；两个闭环演示分别展示了"实现错误一轮修好"和"规约本身有问题时 agent 无权改、交给人复核"。

## 2. 问题与动机

- coding agent 产出代码的速度远超人审的速度。可行的分工是：人只审"什么算正确"，实现由 agent 写、由工具判定。
- 现有程序验证器（Boogie、Dafny、Verus）面向人设计，失败信息是给人看的，没有"规约锁定 + agent 权限边界 + 结构化反馈"这一层。
- TensorLean 证明了生产级 GPU kernel 可以被形式化验证（PTX 级、Lean 4 内核检查），但它开源的是 PTX 语义、规约和已导出的证明，验证引擎没有开源；人需要写规约和断言提示，机器负责产生并重构证明。
- 因此本项目选择源码级（Boogie++ / Triton）的自动判定路线，把验证结果变成 agent 可消费的反馈，并保证 agent 不能动规约。

## 3. 目标与范围

**做**：通用命令式程序的 Hoare 风格验证（部分正确性）；面向 agent 的结构化失败反馈；规约锁定与权限边界；Triton 逐元素内核的验证；与真实 GPU 执行结果的对照。

**不做**：Lean 式证明重构与独立证明检查；PTX 级验证；浮点与误差界；定宽整数溢出；通用并发；自动推断循环不变式；多过程与模块化契约。

## 4. 方法

### 4.1 核心验证器

程序用 Boogie++ 描述：单个 `procedure`，带 `requires` / `ensures`，体内有赋值、map 元素赋值、`if`、`while`（必须给 `invariant`）、`assert` / `assume` / `havoc` / `skip`，表达式支持 `+ - *`、比较、`&& || !`、`==>`、`forall` / `exists`、map 读取 `a[i]` 与更新 `a[i := v]`。

验证条件按标准规则生成：入口（`pre ⇒ wp(体, post)`）、保持（`I ∧ b ⇒ wp(循环体, I)`）、退出（`I ∧ ¬b ⇒ post`）。每条 VC 翻译成 SMT-LIB，检查其否定：`unsat` 通过，`sat` 给出反例，`unknown` 或超时拒收。替换是避免变量捕获的；`havoc` 引入的新名字按"后继公式里尚未出现"确定性选取，所以同一输入总得到同一条 VC。

### 4.2 失败分类与反例可信度

VC 里的变量是全程量化的，反例可能落在程序不可达的状态。找到反例后，求解器带着程序前条件再解一次：成功则反例满足前条件，失败则如实标注"反例不满足前条件，可能是不可达状态"。结论文字也改成"可能是实现错误或循环不变式不足"，而不是断言程序错。

### 4.3 规约锁定

规约 hash 只覆盖对外规约：Boogie++ 的 `requires` / `ensures`、参数签名和 `assume` 语句；Triton 的 docstring 规约行。实现和内部不变式不参与，改排版也不算改规约。人工确认后用 `lock` 子命令写入 `<文件>.lock.json`，之后每次验证先核对，不一致直接拒收（退出码 3）。

### 4.4 agent 修复闭环

`boogiefv.agent_loop` 循环：验证 → 把失败项整理成 JSON 反馈 → agent 交补丁 → 比对规约 hash → 再验证。改动规约的补丁直接退回且不落盘，并把"你改了规约"作为反馈交还；连续两次被退回或轮数用尽就停下交给人。agent 可插拔：`manual`、`scripted`、`anthropic`。

### 4.5 Triton 子集前端

一个 Triton 内核对所有 lane 的行为，是"同一个标量程序作用在不同的 lane 下标上"。前端引入符号 `__pid` 与符号 `__lane`（`0 <= __lane < BLOCK`），把每个 tile 值取成"第 `__lane` 个元素"，内核体就降级成标量 Boogie++ 程序。解析用 Python 标准库 `ast`，验证器不依赖 Triton。

"所有 lane 合起来也对"由自动生成的旁条件保证，每条是一个独立的 Boogie++ 过程：

| 旁条件 | 内容 |
|---|---|
| 不重叠 | 同一次写入里，任意两个不同的 (pid, lane) 地址不同 |
| 覆盖性 | 输出区间里每个下标都被某个 (pid, lane) 写到 |
| 读写独立 | 同一指针上，其他 lane 的写入地址不等于本 lane 的读取地址 |
| frame | 掩码为假的 lane 不改写该地址 |

逐 lane 过程还会为每次访存插入越界 `assert`（需要用 `size:` 声明大小）。

## 5. 实现

| 模块 | 职责 |
|---|---|
| `ast_nodes.py` | 表达式、布尔表达式、语句、过程的 AST；避免捕获的替换；类型字符串工具 |
| `parser.py` | 词法分析与表达式解析 |
| `boogie_parser.py` | 过程头、规约子句、语句、map 下标与量词 |
| `semantic.py` | 声明、作用域、类型检查（含 map 与量词） |
| `vcgen.py` | wp 与 VC 生成 |
| `solver.py` | SMT-LIB 生成、Z3 求解、反例提取与前条件精化 |
| `speclock.py` | 规约 hash、lock 文件读写 |
| `triton_frontend.py` | Triton 子集解析、逐 lane 降级、旁条件生成 |
| `agent_loop.py` | 修复闭环与三种 agent 驱动 |
| `verify.py` / `__main__.py` | 流程编排、文本与 JSON 报告、命令行 |

命令行：

```bash
uv run boogiefv examples/boogie/array_fill.bpl          # Boogie++ 程序
uv run boogiefv --triton examples/triton/vector_add.py   # Triton 内核
uv run boogiefv --json examples/boogie/offbyone.bpl      # 结构化报告
uv run boogiefv lock --triton examples/triton/vector_add.py
uv run python -m boogiefv.agent_loop --triton examples/triton/vector_add_bug.py
```

退出码：0 通过，1 有反例，2 unknown 或输入错误，3 规约锁定被破坏。

## 6. 评估

### 6.1 单元测试

65 个测试全部通过（GitHub Actions 每次 push 自动运行），覆盖：核心语言与解析、声明/类型检查、map 与量词、替换避免捕获、反例前条件标注、JSON 结构、Triton 六个示例与七类不支持语法的报错、规约锁定、闭环的八种轨迹。

### 6.2 Triton 内核

| 内核 | 结论 | 过程数 | 耗时 |
|---|---|---|---|
| `vector_add.py` | PASS | 3 | 17.6 ms |
| `scale.py` | PASS | 3 | 15.1 ms |
| `relu.py` | PASS | 3 | 18.2 ms |
| `inplace_add.py` | PASS | 4 | 34.7 ms |
| `vector_add_bug.py`（写成 `x - y`） | FAIL，反例正确 | 3 | 26.7 ms |
| `oob.py`（无掩码） | FAIL，越界 `assert` 触发 | 3 | 18.9 ms |

Boogie++ 侧 11 个示例（数组填充、量词规约、off-by-one、非线性算术等）耗时 1.3–13.1 ms。

### 6.3 GPU 对照

`tools/gpu_diff.py` 在真实 GPU 上运行同一批内核，与纯 Python 参考实现比对（RTX A6000，sm_86，triton 3.9.0，n ∈ {0, 1, 127, 128, 129, 1000}，共 36 组，输出见 `docs/gpu-diff-output.txt`）：

- 4 个验证通过的内核全部一致，掩码外的哨兵元素未被改写；
- `vector_add_bug` 在 n ≥ 1 时与参考不符；
- `oob` 在 n 不是 128 的整数倍时改写了边界外的哨兵元素。

也就是说，验证结论与实际执行在这批用例上完全一致：验证通过的都对，被拒收的都真的有问题。

### 6.4 agent 闭环演示

见 `docs/agent-loop-demo.md`：

- **实现错误**：规约正确、内核把 `x + y` 写成 `x - y`，反馈给出失败过程、源码行和反例，agent 一轮修好并通过。
- **规约本身有问题**：内核缺掩码，agent 补上掩码后仍失败，因为后条件要求 n 之外的 lane 也满足；agent 无权改规约，流程停下，由人改规约并重新 lock 后通过。

### 6.5 与 TensorLean 的对比

| 维度 | TensorLean | BoogieFV |
|---|---|---|
| 验证对象 | 编译后的 PTX | Triton 源码、Boogie++ 程序 |
| 结论形式 | Lean 4 内核检查的证明 | Z3 对 VC 的判定（信任 Z3） |
| 并发处理 | 符号 happens-before 图 | 逐 lane 分解 + 四类旁条件 |
| 浮点 | 舍入误差界推断 | 不支持 |
| 人的投入 | 规约 + 数学引理 + 断言提示 | 规约（并锁定） |
| agent 闭环 | 无 | 规约锁定 + 结构化反馈 + 修复闭环 |
| 规模 | 143 个 kernel、2078 个实例 | 6 个示例内核 |

## 7. 信任边界与局限

1. **信任 Z3 与 VC 生成器。** 结论是"Z3 判定 VC 有效"，没有独立证明检查；这一点弱于 TensorLean 的"证书重构 + 内核检查"。
2. **验证的是模型。** Triton 前端是本项目对 Triton 子集语义的建模，不是编译器语义；Triton 编译器把内核编译成 PTX 的正确性不在范围内。
3. **启动假设。** 不同指针参数指向互不重叠的内存未验证；docstring 里的 `assumes` 行由人确认。
4. **块大小取具体值。** 覆盖性证明需要具体的 `BLOCK_SIZE`；符号块大小下需要除法与取模。
5. **Triton v1 子集。** 不支持循环、归约、二维 tile、`tl.dot`、浮点；每个指针最多写一次；旁条件生成要求内核体没有分支。
6. **整数是数学整数**，不检查 int32 溢出。
7. **Boogie++ 仍是子集。** 单过程、无过程调用，`modifies` 直接报错；bool 变量不能参与表达式；括号里的算术/布尔仍靠异常回退区分。
8. **闭环的自动评估还没做。** harness 与三种驱动已实现，但"多内核 × 多轮"的统计还没跑；两个演示里的 agent 是本次会话中的 Claude。

## 8. 相关工作

- **Boogie**：中间验证语言与 VC 生成架构，本项目语法的来源。
- **Dafny / Verus**：面向人的 SMT 程序验证器，说明这条路线的可行性。
- **GPUVerify**：把 CUDA/OpenCL kernel 翻译到 Boogie 做竞争与分歧检查，是"kernel → Boogie"的前辈。
- **TensorLean**：PTX 级、Lean 内核检查的生产级 kernel 验证；本项目借鉴了它的规约分层与"不直接信求解器"的思想。

## 9. 后续工作

- 多过程、过程调用与 `modifies`；bool 变量参与表达式；统一的表达式解析。
- Triton：循环（需要不变式提示）、二维 tile、归约、符号块大小下的覆盖性。
- 位向量模式查溢出；浮点与误差界。
- 缩小信任基：让 Z3 出证书并重构成可独立检查的证明。
- 自动评估：更多真实内核，统计 agent 的修复轮数、有无结构化反例的差异、unknown 比例。

## 10. 复现

```bash
uv sync
uv run python -m unittest discover -s tests -v
uv run boogiefv --triton examples/triton/vector_add.py
CUDA_VISIBLE_DEVICES=0 python tools/gpu_diff.py     # 需要带 GPU 的环境
```

设计细节见 `docs/design.md`；参考文献见 `docs/references/`。
