# BoogieFV / Boogie++ 设计说明

> 状态：设计基线。当前代码是可运行的 IMP 原型，不代表本文全部能力已实现。
> 实现顺序以“核心子集可用”为优先，长期目标是形成 Boogie 兼容超集。

## 1. 目标与非目标

### 目标

- 用带规约的 Boogie++ 描述通用命令式程序；
- 自动完成解析、领域扩展降级、wp/VC 生成和 SMT 求解；
- 验证失败时给出可定位、可反馈给 agent 的反例；
- 人工确认并锁定对外规约，agent 只能修改实现和内部证明提示；
- 以 Ascend/TileLang 风格 kernel 作为首个领域扩展。

### 非目标（第一版）

- 完整支持 Python/C/Java 或真实 CANN 编译链；
- 通用并发、网络协议；
- 自动证明任意数学命题；
- 通用浮点误差上界分析；
- 默认证明程序终止性。

## 2. 分层语言设计

Boogie++ 分为核心层与领域扩展层。

### 2.1 核心层

已实现：

- 类型：`int`、`bool`（标量）、`[int]int` 及其嵌套（map，键和值只支持 int）；
- 算术：`+ - *`、一元负号、整数常量、map 读取 `a[i]`、map 更新 `a[i := v]`；
- 比较：`< <= > >= == !=`；
- 布尔：`&& || !`、`true`、`false`、`==>`、`forall x: int :: P`、`exists x: int :: P`；
- 语句：赋值、map 元素赋值 `a[i] := e`、`if`、`while`、`assert`、`assume`、`havoc`、`skip`、`var`；
- 过程：单个 `procedure`、`requires`、`ensures`、`invariant`；
- 声明、作用域与类型检查；量词绑定变量不得与已声明变量重名。

尚未实现：

- 多过程调用、全局变量、`modifies` 和模块化契约（`modifies` 子句目前直接报错，不静默忽略）；
- bool 变量参与表达式。

目标语法向 Boogie 靠拢。早期 IMP 原型使用 `pre/post/inv`，后续迁移为 `requires/ensures/invariant`。

### 2.2 领域扩展层

首个 kernel 扩展支持：

- `kernel`、`tile`；
- `GM<T>`、`UB<T>` 等地址空间标记；
- `GetBlockIdx()`、`GetLaneIdx()`；
- 分块尺寸、线性索引、尾块；
- 简化的 copy/compute 模型。

扩展不是新的验证逻辑。前端负责将领域构造降级为核心层，核心验证器只处理降级后的程序。

## 3. 语义约定

- 整数默认为数学整数，不模拟机器溢出；
- 验证部分正确性：若执行终止，则后条件成立；
- map 更新按函数式语义理解：`a[i := v]` 产生一个新 map；
- `assert P` 要求证明 P；
- `assume P` 将 P 作为前提，属于必须人工审查的信任入口；
- `havoc x` 丢弃 x 的旧值，表示其后可取任意值；新变量名在后继公式里按“尚未出现”确定性选取，同一输入总是得到同一条 VC；
- 替换避免变量捕获：代入量词内部时，若被代入表达式的自由变量会被量词绑定，先给绑定变量改名；
- 真实硬件与 Boogie++ 模型之间的语义提取属于独立信任边界。

后续可增加位向量模式，用 `bv32`/`bv64` 检查定宽整数溢出。

## 4. kernel 降级示例

设计输入：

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

预定义辅助函数：

```text
validLane(b, l) := 0 <= b && 0 <= l && l < 4
index(b, l)     := b * 4 + l
```

降级后，单个 lane 的核心模型为：

```text
procedure addOne_lane(b: int, l: int, n: int,
                      x: [int]int, y: [int]int)
  requires 0 <= b && 0 <= l && l < 4 && n >= 0;
  ensures b * 4 + l < n
          ==> y[b * 4 + l] == x[b * 4 + l] + 1;
{
  var i: int;
  i := b * 4 + l;
  if (i < n) {
    y := y[i := x[i] + 1];
  }
}
```

全称后条件表示整个 kernel 的全局性质。验证器将其拆成单 lane 的局部 VC，再单独检查：

1. 所有合法 lane 的索引区间并集覆盖目标范围；
2. 任意两个不同 lane 的写入索引不重叠；
3. 尾块中的 `i >= n` 不执行写入。

## 5. wp 与验证条件

核心规则：

| 语句 | wp(语句, Q) |
|---|---|
| `skip` | Q |
| `x = e` | Q[e/x] |
| `assert P` | P ∧ Q |
| `assume P` | P ⇒ Q |
| `if b then S1 else S2` | (b ⇒ wp(S1,Q)) ∧ (¬b ⇒ wp(S2,Q)) |
| `a[i] = e` | Q[a[i := e]/a] |
| 语句序列 S1;S2 | wp(S1, wp(S2,Q)) |

while 必须提供不变式 I：

- 入口：前条件推出进入循环时 I 成立；
- 保持：I ∧ 循环条件 ⇒ wp(循环体, I)；
- 退出：I ∧ ¬循环条件 ⇒ 后续后条件。

过程验证为部分正确性。若加入终止性，则每个循环和递归过程还需 variant，并证明其每轮严格下降且有下界。

## 6. 求解与结果

每条 VC 翻译成 SMT-LIB，检查其否定：

- `unsat`：VC 有效，通过；
- `sat`：存在反例，提取模型；
- `unknown` 或超时：不能确认，按拒收处理。

VC 中的变量是全程量化的，因此反例可能落在不可达状态。找到反例后，求解器可附加程序前条件再解一次，使反例尽量对应合法输入；该优化不改变原 VC 的判定。

反例需要映射回：

- Boogie++ 源码位置；
- 失败 VC 类型（入口/保持/退出/断言）；
- 对应规约；
- 变量赋值。

## 7. 结构化输出与 agent 接口

验证结果使用 JSON，CLI 文本只是其展示形式。示意：

```json
{
  "status": "FAIL",
  "spec_version": "sha256:...",
  "failures": [
    {
      "vc_kind": "preserve",
      "source": {"line": 5, "statement": "i = i + 1"},
      "counterexample": {"n": 0, "i": 1, "y": 2},
      "message": "循环体执行后不变式不成立"
    }
  ]
}
```

agent 只允许修改：

- 实现语句；
- 内部循环不变式；
- 不改变对外契约的证明提示。

agent 不得修改：

- 已锁定的前后条件与函数契约；
- 人工确认的假设、公理和硬件模型；
- 用于绕过证明的新增 `assume`。

规约需要变更时，agent 提交 diff 和理由，等待人工复核。最终验证报告绑定规约版本或 hash。

## 8. 程序分析预处理器

按实际需要逐步加入，不为堆功能而加入：

- CFG 构建与不可达代码检测；
- 常量传播、活跃变量分析，缩小 VC；
- 区间/符号抽象解释，提供候选不变式；
- SSA，将变量版本直接映射到 SMT 常量；
- 过程调用图和副作用分析；
- wp 返回 unknown 时，用符号执行尝试补充具体反例。

这些分析的结果是验证辅助信息；最终接受与否仍由验证条件判定。

## 9. 测试与评估

### 当前原型测试

现有 32 个单元测试覆盖：

- 绝对值、线性循环、非线性平方等正确程序；
- off-by-one 和 assert 违反的失败路径；
- 反例满足前条件且确实违反 VC；
- 算术/布尔括号解析回退；
- while 缺少不变式时拒绝；
- skip；
- 未声明变量、bool 赋值、不支持的 map 类型、`modifies` 子句、量词变量遮蔽的拒绝；
- JSON schema、源码行号、规约 hash 和反例前条件标注；
- map 读写与 frame 性质、嵌套 map 更新；
- 循环 + 量词不变式（数组填充）及其写错值时的反例；
- `exists` 量词、替换避免变量捕获、`havoc` 新名字的确定性。

### 后续 benchmark

- 无循环的正确/错误程序；
- 线性不变式循环；
- 数组清零、拷贝、向量加法；
- 分块覆盖、尾块和越界；
- 多过程契约；
- 非线性、量词和 unknown 案例；
- int32/int64 溢出与简单浮点案例（可选扩展）。

评估指标：验证结论正确率、agent 修复轮数、有无结构化反例的修复对比、unknown 比例、运行时间。

官方 Boogie 可作为可选对照后端，对同一批核心程序比较结论和性能。

## 10. 计划目录

```text
src/boogiefv/       解析、AST、分析、VC 生成、求解与 CLI
examples/           示例程序
tests/              单元测试
docs/               设计说明与演示输出
.github/workflows/  自动测试
```

早期 IMP 原型随重构迁移为 Boogie++ 核心子集实现，不再单独扩展 IMP。
