# BoogieFV

**Boogie-based Formal Verification：基于 SMT 求解器与自研 Boogie++ 语言的代码形式化检验工具，支持 Coding Agent 修复闭环。**

**本项目为北京大学软件分析技术（Software Analysis）课程自选项目（2026 秋）**。

BoogieFV 使用自研的 **Boogie++** 语言描述带规约的通用程序。Boogie++ 继承 Boogie 的核心语法，并提供可插拔的领域扩展机制；首个扩展方向是 Ascend/TileLang 风格的 kernel 与 tile 编程。Boogie++ 以形成 Boogie 兼容超集为长期目标；实现将先覆盖核心子集，再逐步补全兼容性。项目自行实现解析、程序分析、最弱前置条件（wp）计算、验证条件生成、SMT 求解与反例回译，并将验证器接入代码智能体的修复循环。

## 项目目标

让 agent 生成的代码必须通过形式化验证才能被接受：

1. 人确认程序应满足的对外规约；
2. 规约确认后锁定，agent 不得自行修改；
3. agent 生成或修复实现，并可调整内部循环不变式；
4. 工具自动完成领域扩展降级、验证条件生成和 Z3 求解；
5. 失败时返回失败规约、反例输入和源码位置；unknown 或超时按拒收处理。

人主要审查规约是否正确，而不是逐行审 agent 生成的实现。

## 目标架构

```text
人的需求
   ↓
agent：生成 Boogie++ 源码与规约
   ↓
自研解析器、类型和作用域检查
   ↓
领域扩展降级为 Boogie 核心语句
   ↓
CFG、数据流分析、候选不变式等预分析
   ↓
自研 wp / VC 生成器
   ↓
SMT-LIB → Z3
   ├─ unsat：通过
   ├─ sat：返回反例与源码位置
   └─ unknown/超时：拒收
   ↓
结构化反馈给 agent；agent 修实现或内部不变式
```

上图是目标架构，并非全部已经实现；具体完成范围见下文“当前状态”。官方 Boogie 只用于语义参考和可选的差分对照，不代替主验证流程。

## Boogie++ 语言

继承的 Boogie 核心设施包括：

- `procedure`、`requires`、`ensures`（`modifies` 在单过程模型下直接报错，不静默忽略）；
- 赋值、if、while、`invariant`；
- `assert`、`assume`、`havoc`；
- map、数组读写和 `forall`/`exists` 量词。

Boogie++ 面向通用代码验证，领域扩展只作为可选前端层。首个扩展方向面向 kernel：

- `kernel` 与 `tile` 等结构；
- `GM`、`UB` 等地址空间标记；
- `GetBlockIdx()`、lane 和 tile 尺寸等分块信息；
- 简化的 copy/compute 模型。

kernel 扩展示例（设计目标语法）：

```text
kernel addOne(x: GM<int>, y: GM<int>, n: int)
  requires n >= 0;
  ensures forall b: int, l: int ::
    validLane(b, l) && index(b, l) < n
    ==> y[index(b, l)] == x[index(b, l)] + 1;
{
  var b: int := GetBlockIdx();
  var l: int := GetLaneIdx();
  var i: int := b * 4 + l;

  if (i < n) {
    y[i] := x[i] + 1;
  }
}
```

其中 `validLane`、`index` 是前端预定义的辅助函数，分别判断 lane 是否合法、计算其线性索引。规约中的全称量词描述整个 kernel 的全局性质；降级时，验证器会把它拆成单个 lane 的局部验证条件，再结合分块覆盖与不重叠条件合成全局结论。

前端会把这些领域概念自动降级为普通 procedure、map、算术公式和量词。扩展提高的是**规约和源码的可读性**，不改变 SMT 验证的理论能力边界；后续可用同一机制接入其他领域，而不是把项目限定为 kernel 工具。

## 规约锁定与 agent 权限

- **锁定内容**：对外前后条件、函数契约、人工确认的假设和公理；锁定后记录版本或 hash。
- **agent 可修改**：实现代码、内部循环不变式等证明提示。
- **agent 不可修改**：已锁定的规约，也不得通过新增 `assume` 绕过证明。
- **规约可能有误时**：agent 停止修改并请求人工复核。
- **最终交付**：实现、锁定规约和与之绑定的验证报告。

循环不变式允许调整，因为它不改变对外正确性要求，且仍须通过入口、保持、退出三类验证条件。

## 验证语义与边界

- 首先支持**部分正确性**：若程序终止，则满足后条件；终止性需要额外的 variant 机制。
- 初始整数采用数学整数；后续可增加 int32/int64 位向量模式验证溢出。
- 浮点部分优先支持 IEEE 语义、NaN/Inf 与运算顺序问题；通用数值误差上界暂缓。
- 通用并发、网络通信不在第一版范围内。
- kernel 扩展只覆盖受限 Ascend/TileLang 风格子集，不代表完整 CANN 或 TileLang。
- 验证结论针对 Boogie++ 的形式化模型；模型与真实硬件之间仍需要可信的语义提取。

## 开发路线

1. **通用 Boogie 核心子集**：解析、类型检查、赋值/if/while、pre/post/inv、自研 wp + Z3。
2. **通用表达能力**：map/数组、量词、过程契约、结构化反例。
3. **可插拔领域扩展机制**：以 kernel/tile 为首个案例，验证分块覆盖、越界、尾块和简单向量算子。
4. **agent 闭环**：规约锁定、失败反馈、实现修复与不变式调整。
5. **评估**：通用程序与 kernel 的 benchmark、修复轮数、有无反例反馈对比、unknown 比例。
6. **可选扩展**：位向量溢出、简单浮点案例、官方 Boogie 差分对照。

## 当前状态

目前已跑通两条验证输入链路：

- **早期 IMP 原型**：赋值、if、while、pre/post/inv；
- **Boogie 核心语法**：单个 procedure、requires/ensures、var、if/else、while/invariant、assert/assume/havoc、`==>` 蕴含，以及 map/数组读写和 `forall`/`exists` 量词。

两条链路共用自研 wp 与 Z3 求解，并已加入：

- 变量声明、作用域与类型检查；
- map/数组读写与量词，替换避免变量捕获；
- JSON 验证报告、源码行号与规约 hash；
- 反例是否满足前条件的标注，以及“实现错误/不变式不足”的失败提示。

现有 **32 个单元测试全部通过**。多过程、完整 Boogie 兼容层和 kernel 扩展尚未实现；`modifies` 子句在单过程模型下直接报错。后续按设计文档继续推进。

详细语义、模块边界和 agent 协议见 [docs/design.md](docs/design.md)。每次 push 或 pull request 会由 GitHub Actions 自动安装环境并运行测试。

运行方式（uv 管理环境）：

```bash
uv sync
uv run boogiefv examples/abs.imp
uv run boogiefv examples/boogie/double.bpl
uv run boogiefv examples/boogie/array_fill.bpl   # 循环 + map + 量词不变式
uv run boogiefv examples/boogie/offbyone.bpl  # FAIL，并给出反例
uv run python -m unittest discover -s tests -v
```

原型示例输出存档见 `docs/demo-output.txt` 和 `docs/boogie-demo-output.txt`。

## 参考与相关工作

- **Boogie**：中间验证语言与 VC 生成架构；
- **Dafny**：真实语言经 Boogie 接入 SMT 的代表；
- **GPUVerify**：将 GPU kernel 的领域语义翻译到 Boogie/Z3 的代表；
- **TensorLean**：面向生产级 NVIDIA GPU kernel 的 PTX 级形式化验证框架，采用张量级规约、happens-before 并发模型、半环不变式推断和浮点容差证明；其“数学与内存布局解耦”的规约设计尤其值得本项目借鉴。参见[仓库](https://github.com/TensorLean/TensorLean)与[官方博客](https://tensorlean.ai)（截至记录时，论文与源码尚未正式发布）；
- **TileLang / Triton / Ascend C**：首个 kernel 领域扩展的抽象设计参考；
- **Lean**：交互式定理证明，与本项目的自动 SMT 验证形成互补。
