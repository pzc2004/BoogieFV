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

评估结果：336 个单元测试全部通过；25 个示例内核文件中 19 个验证通过，6 个故意写错的被拒收（4 个给出反例，1 个被前端拒绝）；12 个普通 Python 示例中 10 个验证通过，2 个故意写错的被拒收；TensorLean 报过的五类 bug 的最小复现全部被拒收、修好的版本全部通过；131 组 GPU 对照全部符合期望；340 个注入错误的变异体里 332 个被拒收，漏过的 8 个经 GPU 确认是等价变异体；三个闭环演示分别展示了"实现错误一轮修好""规约本身有问题时 agent 无权改、交给人复核"和"逐 lane 没错但 lane 之间互相覆盖"；bug 分类体系的 22 个样例里，19 个带 bug 的代码被验证器拒收，1 个被前端拒绝，2 个漏检（原子操作的返回值、规约太弱）都在触发数据上按固定调度重放出错。

## 2. 问题与动机

- coding agent 产出代码的速度远超人审的速度。可行的分工是：人只审"什么算正确"，实现由 agent 写、由工具判定。
- 现有程序验证器（Boogie、Dafny、Verus）面向人设计，失败信息是给人看的，没有"规约锁定 + agent 权限边界 + 结构化反馈"这一层。
- TensorLean 证明了生产级 GPU kernel 可以被形式化验证（PTX 级、Lean 4 内核检查），但它开源的是 PTX 语义、规约和已导出的证明，验证引擎没有开源；人需要写规约和断言提示，机器负责产生并重构证明。
- 因此本项目选择源码级（Boogie++ / Triton）的自动判定路线，把验证结果变成 agent 可消费的反馈，并保证 agent 不能动规约。

## 3. 目标与范围

**做**：通用命令式程序的 Hoare 风格验证（部分正确性，循环写了 `decreases` 时同时证明终止）；面向 agent 的结构化失败反馈；规约锁定与权限边界；Triton 逐元素内核（一维与二维 tile）的验证；与真实 GPU 执行结果的对照。

**不做**：Lean 式证明重构与独立证明检查；PTX 级验证；浮点与误差界；无符号定宽整数；通用并发；自动推断循环不变式（只自动补进循环之前变量的定义式和不变的前条件）。

## 4. 方法

### 4.1 核心验证器

程序用 Boogie++ 描述：一个源文件可以有全局变量和多个 `procedure`（最后一个是入口），带 `requires` / `ensures` / `modifies`，过程之间用 `call r := f(a)` 按契约调用，`ensures` 里可以用 `old(e)` 指入口时的值；过程体内有赋值、map 元素赋值、`if`、`while`（必须给 `invariant`，可选 `decreases`）、`assert` / `assume` / `havoc` / `skip`，表达式支持 `+ - *`、`div` / `mod`（除数限正整数常量）、比较、`&& || !`、`==>`、`forall` / `exists`、map 读取 `a[i]` 与更新 `a[i := v]`。bool 变量可以赋值、出现在布尔表达式和循环条件里；括号里的内容先按完整表达式解析，再由外层上下文决定是算术还是布尔。`bv8` / `bv16` / `bv32` / `bv64` 是补码整数：算术回绕、比较按有符号数，map 的键和值也可以是位向量。`f32` 是 IEEE 754 单精度浮点：`+ - * /` 按就近舍入（roundTiesToEven）计算，可以溢出成无穷或产生 NaN；比较按 IEEE 语义：`< <= > >= ==` 遇到 NaN 为假，`!=` 为真（NaN 不等于自身）；int 与 f32 不能直接混用。`isnan(e)` / `isinf(e)` / `isfinite(e)` 判 NaN 与无穷，`samebits(a, b)` 判逐位相同（NaN 与自身逐位相同，所以“没被改过”要用它）。未解释函数与公理：`function f(x: int): int;` 声明函数，`axiom forall x: int :: P;` 给出公理；函数要声明在使用它的过程之前，公理里的自由变量要显式用 forall 绑定，公理是每条 VC 的前提，未解释函数也进规约 hash。`ite(c, a, b)` 是算术表达式里的条件选择，两个分支的类型必须一致。

验证条件按标准规则生成：入口（`pre ⇒ wp(体, post)`）、保持（`I ∧ b ⇒ wp(循环体, I)`）、退出（`I ∧ ¬b ⇒ post`）；写了 `decreases e` 再加两条：度量非负（`I ∧ b ⇒ e ≥ 0`）与严格下降（`I ∧ b ⇒ wp(循环体, e < e₀)`，`e₀` 是这一轮开始时的值，用新变量记下）。嵌套在别的循环或 `if` 分支里的循环，保持与退出两条 VC 的前提还带上外层循环的不变式与条件、外层分支的条件。过程调用不展开实现：`wp(call r := f(a), Q) = Pre_f[a] ∧ ∀ 被修改的全局变量', 返回值' :: (Post_f[…] ⇒ Q[…])`。每条 VC 翻译成 SMT-LIB，检查其否定：`unsat` 通过，`sat` 给出反例，`unknown` 或超时拒收。替换是避免变量捕获的；`havoc` 引入的新名字按"后继公式里尚未出现"确定性选取，所以同一输入总得到同一条 VC。含 f32 的过程按顶层合取项把 VC 拆开（每条断言、每条后条件一条），并先做常量折叠：浮点理论下 Z3 对大公式会超时。

### 4.2 失败分类与反例可信度

VC 里的变量是全程量化的，反例可能落在程序不可达的状态。找到反例后，求解器带着程序前条件再解一次：成功则反例满足前条件，失败则如实标注"反例不满足前条件，可能是不可达状态"。结论文字也改成"可能是实现错误或循环不变式不足"，而不是断言程序错。

### 4.3 规约锁定

规约 hash 只覆盖对外规约：Boogie++ 的全局变量、未解释函数与公理、每个过程的签名、`requires` / `ensures` / `modifies` 和过程体里的 `assume`；Triton 与 Python 的 docstring 规约行加参数签名。实现、内部循环不变式和终止度量不参与（`invariant:` / `decreases:` 行是证明提示，agent 可以调整），改排版也不算改规约。人工确认后用 `lock` 子命令写入 `<文件>.lock.json`，之后每次验证先核对，不一致直接拒收（退出码 3）。

### 4.4 agent 修复闭环

`boogiefv.agent_loop` 循环：验证 → 把失败项整理成 JSON 反馈 → agent 交补丁 → 比对规约 hash → 再验证。改动规约的补丁直接退回且不落盘，并把"你改了规约"作为反馈交还；累计两次被退回或轮数用尽就停下交给人。agent 可插拔：`manual`、`scripted`。

### 4.5 Triton 子集前端

一个 Triton 内核对所有 lane 的行为，是"同一个标量程序作用在不同的 lane 下标上"。前端引入符号 `__pid0` 与符号 `__lane0`（`0 <= __lane0 < BLOCK`），把每个 tile 值取成"第 `__lane0` 个元素"，内核体就降级成标量 Boogie++ 程序。解析用 Python 标准库 `ast`，验证器不依赖 Triton。二维 tile（`[:, None]` / `[None, :]`）相应引入 `__pid1`、`__lane1`，每个值记下形状并按 NumPy 规则广播。

内核体可以有 `if` 分支：旁条件按分支组合逐条路径生成，不重叠同时覆盖同一条路径上的写入和不同路径上的写入，覆盖性对各条路径上的写入取析取。

docstring 里写 `overflow: int32`（或命令行加 `--overflow`）时打开溢出检查：逐 lane 过程为每个算术运算的结果插入范围断言。整数的模型是数学整数，机器上的 int32 会回绕；只要每个中间结果都在 int32 范围内，两者一致，旁条件的结论就仍然成立。输入数据或启动网格数没有上界时会报溢出，并定位到具体的语句行。

指针的元素类型默认是 int；`dtype: <指针> = f32` 声明为 IEEE 754 单精度浮点（`dtype: <标量参数> = f32` 声明浮点标量）。f32 值支持 `+ - * /`（就近舍入，可以溢出成无穷或产生 NaN）、比较、`tl.where`、`tl.maximum` / `tl.minimum`（按 maxNum / minNum：只有一个操作数是 NaN 时返回另一个）、`tl.full`、`tl.atomic_add`；整数字面量可以直接出现在 f32 表达式里，int 变量不行；浮点 tile 的 `tl.max` / `tl.min` 暂不支持。规约里 `read(p, off)` 读到的就是 f32 值，可以用 `isfinite(...)`、`isnan(...)`、`samebits(a, b)`；被掩码屏蔽的地址“没被改过”按逐位相同判断。`overflow: f32` 为每个浮点运算的结果插入有限性断言，失败时定位到具体的语句行。

内建求和 `tl.sum(x, axis=d)` 与规约里的 `sum(p, a, b)`：`sum(p, a, b)` 表示 `p[a] + … + p[b-1]`（按 lane 从小到大依次相加），`tl.sum` 展开成循环，不变式直接引用未解释函数 `__sumi`。输入必须直接来自不带掩码的 `tl.load`，地址里 lane 的步长必须是 1，只支持 int 指针。公理里递归出现的位置换成另一个符号，循环体里 assume 一步展开用到的桥接等式，所以求解器只展开一步。

同一元素类型的指针共用一张内存图（int 用 `mem`，f32 用 `memf`），地址是绝对地址，所以指针之间是否重叠由地址决定，不再假设“不同指针指向互不重叠的内存”。`disjoint:` 声明的指针对按区间不重叠处理，这是人给的前提；没声明的指针对按可能重叠处理，跨指针的读写独立与写写不重叠也生成旁条件，证不出来就拒收。原地操作可以写 `assumes: out_ptr == x_ptr`。

一个文件里可以有多个内核。文件开头的 docstring 用 `launch:` 声明启动顺序：分号分隔阶段，阶段之间顺序执行，同一阶段里的内核并发执行。并发阶段里的内核，一方写的缓冲区不能是另一方读或写的缓冲区，除非在文件级 `disjoint:` 里声明它们不重叠；否则直接拒收并列出所有冲突的缓冲区。顺序启动的内核之间没有竞争。

`tl.debug_barrier()` 把内核切成几段，目前只能出现在内核体顶层（所有 lane 走到的 barrier 序列相同）。逐 lane 过程里每段各用一张内存图 `mem{k}`（以及这一段开始时的快照 `mem{k}__old`），`old_read` 读的是内核入口时的内存 `mem__entry`；barrier 处发出 Boogie++ 的 `barrier;` 语句，下一段的前提以 `assume` 的形式放在它之后。旁条件只比较同一段内的访存，所以 barrier 之后读别的 lane 在 barrier 之前写的地址是允许的。每个 barrier 配一行 `barrier:`，说明这一段结束时内存满足什么（写法与 `ensures` 相同）。验证分两步：逐 lane 过程在 barrier 前 `assert` 这条不变式（本 lane 写的那几个地址满足它）；再由一个抬升过程把它变成“覆盖范围内每个地址都成立”的形式——任取地址 c，取写到它的见证 lane（`pid = min(c div 块长, 程序数 - 1)`、`lane = c - pid * 块长`），假设该 lane 的逐 lane 结论，推出不变式在 c 处成立。这个假设由逐 lane 过程的验证和这一段的写写不重叠保证（c 只被见证 lane 写），见证 lane 确实写到 c 由这一段单独的覆盖性旁条件保证。抬升要求不变式里 `read(p, e)` 的 `p` 在这一段被写入时 `e` 是这一段写入用的 tile 变量、这一段把 `p` 整片写满，不变式里不能引用读进来的值；不满足就报错。目前只支持一维 grid、不带 `tl.atomic_add` 的内核。`barrier:` 行进规约 hash。并发结构在 `concurrency.py` 里显式化成一张先后顺序图：节点是访存与 barrier，边是程序顺序（只在同一个 lane 上成立）与同步（顶层 barrier 的段序）；旁条件只为图上无序的冲突访问对生成，各阶段的内存图和阶段间事实的抬升也在这一层。

`tl.atomic_add` 的内存安全照常验证：越界，以及它与非原子读写之间没有冲突；两个原子操作之间允许命中同一个地址。原子操作的返回值取决于调度顺序，不能出现在 `ensures` 里。功能规约写成 `ensures: all(read(p, i) == old_read(p, i) + atomic_sum(p, i) for i in range(n))`：每个地址的最终值等于旧值加上内核里所有命中它的原子加的贡献之和。验证按顺序化进行：把 (pid, lane) 按固定顺序逐个执行一遍读-改-写，用未解释函数 `__asum(a, k)` 记下前 k 个 lane 对地址 a 的贡献，循环不变式说 `mem[a] == mem__old[a] + __asum1(a, k)`，每一步用 `assume` 的公理把 `__asum1` 展开一次（`__asum(a, k)` 是前 k 个 lane 的贡献之和）；int 加法可交换，所以结论与真实执行顺序无关。贡献的地址和值取自内核的原子加语句，规约不对它们另提要求。目前只支持只用原子加写入、没有循环、一维 grid、恰好一个被写的 int 指针的内核，读写的指针要用 `disjoint:` 声明不重叠。

内核体可以有 `for k in range(...)` 循环：翻译成 Boogie++ 的 `while`，循环不变式由 docstring 的 `invariant:` 行给出。规约里用 `all(条件 for j in range(a, b))` / `any(...)` 写有界量词，max / min 这类归约因此可以写成显式循环加量词不变式。循环之前定义且循环里不改写的变量、循环体不改写的前条件、布尔 tile 的 0/1 范围会自动补进不变式。旁条件只重放一遍循环体：循环体里可以有 `tl.store`，但写入地址和掩码不能依赖循环变量或循环里赋值的变量；循环体里读过的指针不能再被写入。循环里写内存时，不变式要说明循环结束时的内存状态（包括被掩码屏蔽的地址没有变）。

内建归约 `tl.max(x, axis=d)` / `tl.min(x, axis=d)` 展开成带量词不变式的循环：结果不小于（不大于）每个元素，且等于某个元素或仍是初始值。输入必须直接来自不带掩码的 `tl.load`。结果形状与 Triton 一致：去掉被归约的那一维。归约结果与被归约的 lane 无关，所以按行归约后写回一行的地址时，同一行的各 lane 写同一个地址、同一个值，旁条件只对相关的 (pid, lane) 要求地址不同；每个程序写一个标量（`tl.store(out_ptr + pid, m)`）同理。

"所有 lane 合起来也对"由自动生成的旁条件保证。前三类各是一个独立的 Boogie++ 过程；frame 作为逐 lane 过程的后条件生成：

| 旁条件 | 内容 |
|---|---|
| 不重叠 | 同一次写入里，任意两个不同的、掩码为真的 (pid, lane) 地址不同（地址和值都与某些 lane 无关的冗余写入按良性处理） |
| 覆盖性 | 声明的输出地址空间里，每个地址都被某个掩码为真的 (pid, lane) 写到 |
| 读写独立 | 其他 lane 的写入地址不等于本 lane 的读取地址（跨指针也算） |
| frame | 掩码为假的 lane 不改写该地址 |

覆盖性一般用存在量词表达；偏移是“程序号 × 块长 + lane”时前端自动取显式见证 `pid = min(c div A, 程序数 - 1)`、`lane = c - pid * A`，不需要量词。二维内核的地址是两个轴的乘积，四个变量的存在量词 Z3 解不出来（实测默认策略和 `qe`、`qe2` 等量词消去策略在 20 秒内全部超时），所以二维内核要另外用 `covers:` 声明输出地址空间、用 `tiles:` 说明每个坐标由哪条轴的 tile 铺满，前端对每个坐标取同样的显式见证。这个取法在覆盖成立时一定能取到，所以断言失败就是真的没覆盖到。`div` / `mod` 因此进入 Boogie++ 核心，除数限正整数常量。

逐 lane 过程还会为每次访存插入越界 `assert`（需要用 `size:` 声明大小）。地址可以依赖读进来的数据（gather），下标的范围写在 `requires` 里；`requires` 可以引用第一次 `tl.load` 之前定义的内核变量。

失败反馈里的行号是内核源码行号。越界时把反例代入逐 lane 过程具体执行一遍，定位到不成立的那条访存断言；后条件不成立定位到 `tl.store`，旁条件定位到对应的 `tl.store` / `tl.load`。

### 4.6 普通 Python 子集前端

`--python` 验证带类型标注的普通 Python 函数：顶层 `def`（最后一个是入口），规约写在 docstring 里（`requires:` / `ensures:` / `invariant:` / `decreases:` / `overflow: int32`）。支持的类型是 `int`、`bool`、`list[int]`；语句是赋值、增量赋值、`if` / `elif` / `else`、`while`、`for k in range(...)`、`return`（只能在末尾，或最后一条 `if` / `else` 的每个分支都以 `return` 结尾）、`assert`、`pass`、`a.append(v)` 和函数调用；表达式是整数与布尔字面量、`+ - * // %`（除数是正整数常量）、比较、`and` / `or` / `not`、`len(a)`、`a[i]`。规约里 `result` 是返回值，`old(e)` 是入口时的值，还可以用 `all` / `any` 有界量词和 `sum(a, lo, hi)`。

`list[int]` 建模成一张整数 map 加一个长度变量 `a__len`：下标读写带越界断言，`append` 在 `a__len` 处写入再把长度加一，列表参数自动带上 `a__len >= 0`。列表按值传递，没有别名。函数调用按契约验证（被调用的函数要写 `ensures:`），不展开实现；不支持递归。失败时把反例代入执行轨迹定位到具体的语句行（下标越界、`assert` 不成立、溢出），循环不变式保持不住或后条件推不出时定位到循环那一行。

### 4.7 具体执行、调度重放与 bug 分类体系

验证器回答"对所有输入都成立吗"。为了回答"在这组输入上发生了什么"，加了一层具体执行：`interp.py` 是 Boogie++ 的具体解释器，把过程体在给定输入上逐条执行，收集不成立的断言与规约。执行是协程式的——过程体里每条读内存、写内存之前都让出一次，由调度器决定下一步让哪个 lane 继续（检查前条件、后条件时的读取不让出）；量词和未解释函数没有具体含义，遇到时记为"未检查"；`havoc` 没有具体取值，执行到它会中止并记为"未检查"。

`schedule.py` 是调度器。Triton 内核的并发单位是 (pid, lane)，每个 lane 把逐 lane 过程执行一遍，读写同一块内存；调度器按 `sequential`（逐个执行到底）、`reverse`（逆序）、`interleaved`（所有 lane 轮流各走一步）三种调度各跑一遍，也可以用触发数据里的 `order` 指定哪几个 lane、按什么顺序执行。`tl.atomic_add` 的读-改-写在重放时不可被打断。带 barrier 的内核按段推进：每个 lane 先跑完这一段，所有 lane 都走到 barrier 之后才一起进入下一段，下一段的内存是上一段所有 lane 写完的内存；`barrier;` 语句在解释器里让出，前条件里求不了的量词按假设成立处理。同一份触发数据换一种调度，最终内存不同就是数据竞争。Python 前端直接执行入口函数。

`explore.py` 是有界模型检测：把每个 lane 当成协程，每次访存之前都可以让给别的 lane，用动态偏序约简（DPOR）只探索可能产生不同结果的交错——两次访存访问同一地址且至少一个是写才算相关。这是无状态模型检测，每条要探索的执行都从头重放，所以规模只能很小（几个 lane）。它回答“可能发生什么”，和验证器的“一定不会发生什么”互补：`tools/bug_taxonomy.py --explore` 对每个样例列出穷举出的执行条数和最终状态种数。

`bugtax.py` 读 `bugs/` 下的分类体系：`taxonomy.json` 是自顶向下的缺陷分类（症状 → 细分 → 叶子，节点可以有多个父节点），叶子挂样例；`cases/<id>/case.json` 给出带 bug 的代码、修好的代码、触发数据和预期结论。每个样例给出两个结论：验证器的静态结论，以及重放结论（断言失败 / 后条件不成立 / 前提不成立 / 结果依赖调度 / 结果与修好的版本不同 / 不终止 / 正常）。两者对不上，就是验证器查不出来的 bug 类型。

`bugs/viewer/` 是这套数据的可视化前端（`uv run python tools/bug_taxonomy_viewer.py`，只监听 127.0.0.1）：不依赖任何框架，代码里不写死任何数据——分类树、样例、代码、触发数据都在运行时读 `bugs/taxonomy.json` 和 `bugs/cases/*/case.json`，结论的显示文字和验证、重放的结果来自本地服务的两个接口（`/api/meta` 取 `bugtax.meta()` 的常量，`/api/check/<样例 id>` 现场跑验证器与重放并返回每种调度下的最终状态）。页面有分类树、检出矩阵和样例详情（代码与逐行差异、触发数据、不同调度下最终状态有差异的地址）。

## 5. 实现

| 模块 | 职责 |
|---|---|
| `ast_nodes.py` | 表达式、布尔表达式、语句、过程的 AST；避免捕获的替换；类型字符串工具 |
| `parser.py` | 词法分析与表达式解析 |
| `boogie_parser.py` | 过程头、规约子句、语句、map 下标与量词 |
| `semantic.py` | 声明、作用域、类型检查（含 map 与量词） |
| `vcgen.py` | wp 与 VC 生成 |
| `solver.py` | SMT-LIB 生成、Z3 求解、反例提取与前条件精化 |
| `f32.py` | f32 的具体算术（精确值 + 就近舍入），反例重放与具体执行共用 |
| `interp.py` | Boogie++ 具体解释器（协程式：每次访存前让出） |
| `schedule.py` | 触发数据上的调度器：按固定顺序执行逐 lane 过程 |
| `bugtax.py` | bug 分类体系与样例的加载、验证、重放 |
| `explore.py` | 有界模型检测：用 DPOR 穷举逐 lane 过程的交错 |
| `speclock.py` | 规约 hash、lock 文件读写 |
| `triton/` | Triton 子集前端：`context`（规约行与网格）、`expressions` / `builtins` / `statements`（逐 lane 降级）、`concurrency`（先后顺序图）、`side_conditions`（旁条件）、`atomic`（原子加的功能规约）、`replay`（失败定位）、`frontend`（入口） |
| `pyfront/` | 普通 Python 子集前端：`syntax`（标注、规约行、return 位置）、`translator`（函数体翻译）、`frontend`（入口与失败定位） |
| `agent_loop.py` | 修复闭环与两种 agent 驱动 |
| `verify.py` / `__main__.py` | 流程编排、文本与 JSON 报告、命令行 |

命令行：

```bash
uv run boogiefv examples/boogie/array_fill.bpl          # Boogie++ 程序
uv run boogiefv --triton examples/triton/vector_add.py   # Triton 内核
uv run boogiefv --json examples/boogie/offbyone.bpl      # 结构化报告
uv run boogiefv lock --triton examples/triton/vector_add.py
uv run boogiefv lock --triton examples/triton/vector_add_bug.py      # 闭环要求目标文件已有 lock
uv run python -m boogiefv.agent_loop --triton examples/triton/vector_add_bug.py
uv run python tools/bug_taxonomy.py                           # 分类树与各样例的结论
uv run python tools/bug_taxonomy_viewer.py                    # 可视化前端
```

退出码：0 通过，1 有反例，2 unknown 或输入错误，3 规约锁定被破坏。`agent_loop` 的退出码是 0 通过、1 未通过、2 输入错误。

## 6. 评估

### 6.1 单元测试

336 个测试全部通过（GitHub Actions 每次 push 自动运行），覆盖：核心语言与解析、声明/类型检查、map 与量词、多过程调用与 `modifies`、`div` / `mod`、bool 变量、四种宽度的位向量回绕与有符号比较、替换避免捕获、反例前条件标注、结构化的数组反例、JSON 结构、Triton 示例与不支持语法的报错、二维 tile 及其报错、内核体分支、循环与有界量词、内建归约与冗余写入、f32（核心与 Triton 前端）、未解释函数与公理、ite、tl.sum、原子加的功能规约（顺序化）、普通 Python 子集（列表、循环、调用、规约锁定）、终止度量 `decreases`（核心与 Python 前端；外层循环的下降条件经过内层循环时要用内层循环的退出 VC）、barrier 分段（两段内核验证通过；缺 barrier 被读写独立旁条件拒收；barrier: 不变式写错、第二段读错地址被拒收；barrier 在分支或循环里、barrier: 行数不对、不变式读的不是本 lane 写的地址、与 tl.atomic_add 混用被拒绝；重放与穷举交错按段推进）、并发层（先后顺序图的节点与边、无序与竞态义务）、溢出检查、失败定位到内核源码行、指针重叠与 `disjoint:`、原子操作、多内核启动顺序、规约锁定、闭环的八种轨迹、具体解释器与调度器（三种调度、丢更新、原子加不被打断、越界与 NaN 的触发数据）、bug 分类体系（结构与全部样例的结论）、可视化前端（前端脚本里不出现任何分类或样例的文字、本地服务的接口与静态文件、前端数据建模用 `node --test` 跑）。

### 6.2 Triton 内核

| 内核 | 结论 | 过程数 | 耗时 |
|---|---|---|---|
| `vector_add.py` | PASS | 5 | 20.0 ms |
| `vector_add_ovf.py`（开 int32 溢出检查） | PASS | 5 | 24.7 ms |
| `scale.py` | PASS | 4 | 13.6 ms |
| `relu.py` | PASS | 4 | 15.9 ms |
| `inplace_add.py` | PASS | 5 | 18.1 ms |
| `add2d.py`（二维 grid） | PASS | 5 | 40.6 ms |
| `transpose.py`（二维 tile） | PASS | 4 | 20.4 ms |
| `gather.py`（地址依赖读入的下标） | PASS | 5 | 20.4 ms |
| `maxpool1d.py`（循环 + 量词不变式） | PASS | 3 | 36.4 ms |
| `loop_store.py`（循环内写入） | PASS | 3 | 18.4 ms |
| `tile_max.py`（内建归约 `tl.max`，按行写回） | PASS | 4 | 45.7 ms |
| `clamp.py`（f32，`tl.maximum` / `tl.minimum`） | PASS | 4 | 259 ms |
| `add_f32.py`（f32 加法，开 f32 溢出检查） | PASS | 5 | 1245 ms |
| `relu_f32.py`（f32，`tl.where`） | PASS | 4 | 29 ms |
| `row_sum.py`（内建求和 `tl.sum`，按行写回） | PASS | 4 | 39 ms |
| `blocksum.py`（`tl.sum` 归约成标量） | PASS | 4 | 21 ms |
| `atomic_scatter_add.py`（原子加，功能规约按顺序化验证） | PASS | 4 | 62 ms |
| `multi_kernel.py`（3 个内核，两阶段） | PASS | 13 | 50.2 ms |
| `vector_add_bug.py`（写成 `x - y`） | FAIL，逐 lane 过程，反例正确 | 5 | 31.4 ms |
| `oob.py`（无掩码） | FAIL，访存越界，第 18 行 | 4 | 15.8 ms |
| `add2d_bug.py`（列偏移漏乘块长） | FAIL，不重叠与覆盖性，反例正确 | 5 | 38.6 ms |
| `scatter_add.py`（非原子 scatter） | FAIL，不重叠、覆盖性、读写独立 | 6 | 39.8 ms |
| `multi_kernel_bug.py`（并发内核读写同一缓冲区） | 前端拒绝，列出全部冲突的缓冲区 | — | — |

过程数是生成的 Boogie++ 过程个数；含 f32 的内核 VC 按合取项拆开，VC 条数会多于过程数（如 `clamp.py` 是 4 个过程、84 条 VC）。

`add2d_bug` 和 `scatter_add` 的逐 lane 过程都是通过的：每个 lane 自己算的地址和值都对。失败的是旁条件——前者相邻程序的列区间重叠，N > 17 时每行最后几列没人写（N = 18 时是最后一列）；后者两个 lane 可能命中同一个下标，于是互相覆盖、有的下标没人写、读到的值可能刚被别的 lane 改掉。

Boogie++ 侧 16 个示例（数组填充、量词规约、off-by-one、非线性算术、int32 回绕、f32、未解释函数与公理、过程调用、全局变量等）耗时 0.9–8.1 ms。

普通 Python 侧 12 个示例（`--python`）：

| 文件 | 结论 | 说明 |
|---|---|---|
| `abs_value.py` | PASS | 分支 |
| `clamp.py` | PASS | 三个函数，调用按契约 |
| `count_even.py` | PASS | 列表、`append`、`for` |
| `fib.py` | PASS | `while`，两个变量 |
| `is_even.py` | PASS | bool 返回值 |
| `is_sorted.py` | PASS | `for` 加不变式里的有界量词 |
| `max_list.py` | PASS | 列表、`while`、`all` / `any` |
| `sum_list.py` | PASS | `for` 加 `sum` 规约 |
| `sum_to.py` | PASS | `while` 加非线性不变式 |
| `sum_to_bug.py` | FAIL，保持 VC | 每次多加 1 |
| `grow_forever.py` | PASS（按部分正确性） | 循环不终止：没写 `decreases`，只验证部分正确性 |
| `index_oob.py` | FAIL，下标越界，第 6 行 | 读了 `a[len(a)]` |

### 6.3 GPU 对照

`tools/gpu_diff.py` 在真实 GPU 上运行同一批内核，与纯 Python 参考实现比对（triton 3.0.0，一维 n ∈ {0, 1, 127, 128, 129, 1000}，tile_max / row_sum 用 M ∈ {16, 32}，blocksum 用 n ∈ {0, 128, 256, 1024}，二维 9 种 M×N，共 131 组，输出见 `docs/gpu-diff-output.txt`）：

- 18 个验证通过的内核全部一致，掩码外的哨兵元素未被改写；
- `vector_add_bug` 在 n ≥ 1 时与参考不符；
- `oob` 在 n 不是 128 的整数倍时改写了边界外的哨兵元素；
- `add2d_bug` 每行覆盖 `ceil(N / 16) + 15` 列，漏写个数 `M × max(0, N − 该值)` 与 GPU 输出逐项吻合；
- `scatter_add` 在 n ≥ 127 时与顺序参考不符（两个 lane 命中同一个下标时丢更新），n ≤ 1 时没有重复下标，与参考一致；
- `atomic_scatter_add` 用原子加，所有 n 都与顺序参考一致；
- `multi_kernel` 按 `launch:` 的两个阶段依次启动，结果与参考一致；
- `tile_max` 在 M = 16、32 两种行数下都与参考一致；
- `clamp`、`add_f32`、`relu_f32` 的输出与 numpy 的 float32 参考值逐元素一致；
- `row_sum` 在 M = 16、32 两种行数下、`blocksum` 在 n = 0、128、256、1024 下都与参考一致。

也就是说，验证结论与实际执行在这批用例上完全一致：验证通过的都对，被拒收的都真的有问题。

### 6.4 变异测试

`tools/mutate.py` 给 16 个验证通过的内核各注入一批实现错误（运算符互换、比较运算符、去掉掩码、轴互换、块长 ±1、循环上界 ±1、二维下标互换、操作数互换、常数 ±1、写入的值取负等），docstring 里的规约不动，每个变异体跑一遍验证器：

| 类别 | 数量 | 含义 |
|---|---|---|
| 拒收 | 263 | 验证器给出反例 |
| 前端 | 69 | 前端拒绝：变异体不在子集内，或 `tiles:` 提示与内核的 tile 划分对不上 |
| 超时 | 0 | 求解器无法判定，按拒收处理 |
| 漏过 | 8 | 验证器判 PASS |

漏过的八个是等价变异体：relu 的 `x > 0` 改成 `x >= 0`（x = 0 时结果相同）；maxpool1d 与 loop_store 循环里的 load 去掉 `other=`（只影响被掩码屏蔽的 lane，不写入）；tile_max 与 row_sum 的 `rows < M` 改成 `<=` 和 `tl.store` 去掉 `mask=`（M 是 16 的整数倍，掩码恒真）；relu_f32 的 `x > 0.0` 改成 `x >= 0.0`（x = 0 时结果相同）。八个都在 GPU 上与参考实现比对，0 处不符。输出见 `docs/mutation-output.txt`。

`atomic_scatter_add` 不在这项统计里：它的功能规约里每个 lane 的贡献取自内核的原子加语句，规约不独立于实现，改掉下标算法不会被告警。

### 6.5 agent 闭环演示

见 `docs/agent-loop-demo.md`：

- **实现错误**：规约正确、内核把 `x + y` 写成 `x - y`，反馈给出失败过程、源码行和反例，agent 一轮修好并通过。
- **规约本身有问题**：内核缺掩码，agent 补上掩码后仍失败，因为后条件要求 n 之外的 lane 也满足；agent 无权改规约，流程停下，由人改规约并重新 lock 后通过。
- **逐 lane 没错，但 lane 之间互相覆盖**：二维内核的列偏移漏乘块长，逐 lane 过程通过，不重叠与覆盖性两条旁条件失败，反例给出互相覆盖的两个 lane 和漏写的列；agent 一轮修好并通过。

### 6.6 与 TensorLean 的对比

| 维度 | TensorLean | BoogieFV |
|---|---|---|
| 验证对象 | 编译后的 PTX | Triton 源码、Boogie++ 程序 |
| 结论形式 | Lean 4 内核检查的证明 | Z3 对 VC 的判定（信任 Z3） |
| 并发处理 | 符号 happens-before 图 | 逐 lane 分解 + 四类旁条件 |
| 浮点 | 舍入误差界推断 | f32 精确建模，没有误差界 |
| 人的投入 | 规约 + 数学引理 + 断言提示 | 规约（并锁定） |
| agent 闭环 | 无 | 规约锁定 + 结构化反馈 + 修复闭环 |
| 规模 | 143 个 kernel、2078 个实例 | 23 个示例内核文件、12 个 Python 函数文件 |

交叉核验：TensorLean 报过的 bug 里，BoogieFV 能查的五类各有一个最小复现（`examples/tensorlean/`），带 bug 的全部被拒收，修好的全部通过；不终止这一类在循环写了 `decreases` 之后也能查（`bugs/cases/infinite_loop/`），死锁没有建模。这些是最小复现，不是那些生产内核本身（它们用 CUDA C++ / CuTe DSL、TMA、warp 特化、`tl.dot`、exp，超出本项目的子集）。

### 6.7 bug 分类体系

`bugs/` 下 43 个分类节点、27 个叶子、22 个样例（`uv run python tools/bug_taxonomy.py`）。带 bug 的代码：19 个被验证器拒收，1 个被前端拒绝，2 个漏检。按大类：

| 大类 | 样例数 | 检出 | 漏检 | 前端拒绝 |
|---|---|---|---|---|
| 内存访问错误 | 5 | 5 | 0 | 0 |
| 并发与数据竞争 | 8 | 6 | 1 | 1 |
| 输出没写全 | 1 | 1 | 0 | 0 |
| 算法与功能错误 | 4 | 4 | 0 | 0 |
| 数值错误 | 2 | 2 | 0 | 0 |
| 不终止 | 1 | 1 | 0 | 0 |
| 规约与前提问题 | 3 | 2 | 1 | 0 |
| 未建模的语义（UB、编译器错误） | 0 | — | — | — |

（一个样例可以归到多个大类，所以各行之和大于 22。）每个样例都在触发数据上按固定调度重放：19 个"检出"的样例重放时确实出错（断言失败、后条件不成立、结果依赖调度、结果与修好的版本不同或不终止），修好的版本全部通过验证；重放时要么正常，要么这组触发数据本身违反它新增的前条件（`int_overflow`、`nan_inf` 报“前提不成立”）。用 `--explore` 穷举参与竞争的 lane 之间的交错：`ww_scatter` 15 条执行、3 种最终状态（换成原子加的版本 4 条执行、1 种），`atomic_return` 26 条执行、6 种，`race_inplace_stencil` 22 条执行、4 种，`missing_barrier` 3 条执行、2 种（补上 barrier 的版本 1 条执行、1 种），修好的版本都是 1 种。两个漏检的样例：

| 样例 | 验证器 | 重放 | 原因 |
|---|---|---|---|
| `atomic_return`：原子操作的返回值依赖调度 | PASS | 正序输出 [0, 1, 3]，逆序 [5, 3, 0] | `tl.atomic_add` 只验证内存安全，返回值不在验证范围内 |
| `weak_spec`：规约太弱 | PASS | 输出与修好的版本不同 | 规约只说了下界；同一份实现补全规约后（`strict.py`）被拒收 |

"未建模的语义"下的未定义行为、编译器错误和死锁没有样例：Boogie++ 把整数当数学整数、不建模同步原语，验证的是 Triton 源码的模型而不是 PTX。

## 7. 信任边界与局限

1. **信任 Z3 与 VC 生成器。** 结论是"Z3 判定 VC 有效"，没有独立证明检查；这一点弱于 TensorLean 的"证书重构 + 内核检查"。
2. **验证的是模型。** Triton 前端是本项目对 Triton 子集语义的建模，不是编译器语义；Triton 编译器把内核编译成 PTX 的正确性不在范围内。
3. **启动假设。** `disjoint:` 声明的指针区间不重叠是人给的前提，不是验证出来的；docstring 里的 `assumes` 行也由人确认。没声明的指针对按可能重叠处理，跨指针的读写独立与写写不重叠由旁条件证明。
4. **块大小和二维步长取具体值。** 覆盖性证明需要具体的块大小；二维内核的步长要用 `const:` 固定，符号步长下地址是非线性约束。
5. **Triton 子集。** 循环需要人给出不变式，循环体内的写入地址不能依赖循环变量；`tl.max` / `tl.min` / `tl.sum` 的输入必须直接来自不带掩码的 `tl.load`，`tl.sum` 还要求 lane 步长为 1 且只支持 int 指针，浮点 tile 的内建归约都不支持；不支持 `tl.dot`；int 与 f32 之间没有转换；`atomic_sum` 功能规约只支持只用原子加写入、没有循环、一维 grid、恰好一个被写的 int 指针，贡献的地址和值取自内核语句；每个指针在每条路径上最多写一次（`tl.atomic_add` 不受此限），分支组合最多 16 条；覆盖性只对声明了 `size:` 或 `covers:` 的输出指针生成，纯原子写的输出不生成；二维覆盖性需要 `covers:` 和 `tiles:` 提示，提示与内核的 tile 划分对不上时前端直接报错。
6. **失败定位的精度。** 越界能定位到具体哪一次访存；后条件不成立只能定位到 `tl.store` 那一行；嵌套 map 的反例仍是截断的文本，这种地址不定位。
7. **整数默认是数学整数。** Boogie++ 的位向量类型按补码回绕，但 Triton 前端不用它：`overflow: int32` 做的是范围检查，回绕本身不在模型里。f32 则按 IEEE 754 精确建模，但 Z3 在浮点公式上时快时慢：含 f32 的 VC 按合取项拆开、ensures 读其他指针走只读视图、超时后换策略重试，极端情况下仍可能超时（按拒收处理）。
8. **多内核只查竞争。** 并发阶段里的内核只检查读写缓冲区不相交，不验证跨内核的数据流：后一个内核的前条件是否由前一个内核保证，没有检查。
9. **Boogie++ 仍是子集。** 不支持递归；bool 变量不能参与算术或与整数比较；`div` / `mod` 的除数限正整数常量；未解释函数不能返回 bool；递归公理要写成“只展开一步”的形式（`function` + `axiom` + 桥接 `assume`），否则求解器可能沿着递归无限实例化而超时。
10. **普通 Python 子集。** 列表按值传递，没有别名（`b = a`、函数返回列表都不支持）；`return` 只能在函数末尾，或最后一条 `if` / `else` 的每个分支都以 `return` 结尾；除数限正整数常量；不支持浮点、异常、类、闭包、递归、生成器、推导式。
11. **重放是在模型上做的。** 具体执行跑的是逐 lane 过程，不是 GPU 上的真实执行；规约里的量词和未解释函数不求值（记为"未检查"），逐 lane 的 frame 条件（"被掩码屏蔽的地址没被改过"）在多 lane 重放时没有意义，不检查。调度只有三种固定模式加触发数据里的 `order`，覆盖不了所有交错。
12. **闭环的自动评估还没做。** harness 与两种驱动已实现，但"多内核 × 多轮"的统计还没跑；三个演示里的 agent 是本次会话中的 Claude。

## 8. 相关工作

- **Boogie**：中间验证语言与 VC 生成架构，本项目语法的来源。
- **Dafny / Verus**：面向人的 SMT 程序验证器，说明这条路线的可行性。
- **GPUVerify**：把 CUDA/OpenCL kernel 翻译到 Boogie 做竞争与分歧检查，是"kernel → Boogie"的前辈。
- **TensorLean**：PTX 级、Lean 内核检查的生产级 kernel 验证；本项目借鉴了它的规约分层与"不直接信求解器"的思想。

## 9. 后续工作

- Triton：浮点 tile 的内建归约、符号块大小与符号步长下的覆盖性、`tl.dot`、独立于内核语句的原子加贡献规约。
- 浮点误差界、浮点 tile 的归约、int 与 f32 的转换；无符号位向量。
- 普通 Python：列表别名与可变对象、提前 `return`、双精度浮点、类与异常。
- 缩小信任基：让 Z3 出证书并重构成可独立检查的证明。
- 自动评估：更多真实内核，统计 agent 的修复轮数、有无结构化反例的差异、unknown 比例。
- 并发与同步，按代价从低到高：
  - **barrier 分段**（GPUVerify 式）：第一版已实现，见 4.5 节。`tl.debug_barrier` 把内核切成段（只能在内核体顶层，所以所有 lane 走到的 barrier 序列相同），每段各用一张内存图，旁条件只比同一段内的访问；`barrier:` 行给出这一段结束时的内存事实，先按逐 lane 结论验证，再结合这一段的不重叠与覆盖性抬升成对所有地址成立的形式交给下一段。还差：分支或循环里的 barrier（需要检查所有 lane 走到同一个 barrier）、二维 grid、与 `tl.atomic_add` 混用。
  - **rely-guarantee**：现在的四条旁条件是 R = 恒等 的特例。给逐 lane 过程加 rely / guarantee 两个二元关系，每条断言加"在 R 下稳定"的检查。原子计数器的返回值可以在这个框架里证（计数器只增、不超过总和）。
  - **权限加共享区域协议**（并发分离逻辑，Viper 式）：内存模型带每地址权限，共享区域带不变式和协议；锁、原子操作、barrier 都按协议转移权限。
  - **有界模型检测**：`explore.py` 已实现 lane 级的 DPOR（穷举交错，列出所有可能的最终内存）；带 barrier 的内核按段推进，弱内存模型还不在里面。
  - **终止性与死锁**：循环的终止性已支持（`decreases` 度量；循环体里没写 `decreases` 的内层循环仍按部分正确性处理）；死锁（内核互相等待）还没有建模。
  - **多 GPU 通信**：把集合通信当契约（每个 rank 一张内存图；all-reduce 的规约要写明归约顺序，因为浮点加法不满足结合律），或者验证 ring / tree 实现本身（远程内存、系统作用域的 release/acquire、轮次不变式），或者对小规模 rank 数做模型检测。

## 10. 复现

```bash
uv sync
uv run python -m unittest discover -s tests -v
uv run boogiefv --triton examples/triton/vector_add.py
uv run python tools/bug_taxonomy.py
uv run python tools/bug_taxonomy_viewer.py      # 浏览器打开 http://127.0.0.1:8765/bugs/viewer/
cd /tmp && CUDA_VISIBLE_DEVICES=0 python /path/to/BoogieFV/tools/gpu_diff.py   # 需要带 GPU 的环境
```

设计细节见 `docs/design.md`；参考文献见 `docs/references/`。
