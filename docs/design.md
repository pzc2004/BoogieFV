# BoogieFV / Boogie++ 设计说明

> 状态：设计基线。当前代码实现的是本文的核心层子集，不代表全部能力已实现。
> 实现顺序以“核心子集可用”为优先，长期目标是形成 Boogie 兼容超集。

## 1. 目标与非目标

### 目标

- 用带规约的 Boogie++ 描述通用命令式程序；
- 自动完成解析、领域扩展降级、wp/VC 生成和 SMT 求解；
- 验证失败时给出可定位、可反馈给 agent 的反例；
- 人工确认并锁定对外规约，agent 只能修改实现和内部证明提示；
- 以 Triton 子集内核作为首个领域扩展，普通 Python 子集作为第二个。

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

- 类型：`int`、`bool`、`bv8` / `bv16` / `bv32` / `bv64`、`f32`（标量），以及键为 `int` 或位向量、值为 `int`、位向量或 `f32` 的 map 及其嵌套；
- 算术：`+ - *`、`div` / `mod`（除数必须是正整数常量，不支持位向量）、一元负号、整数常量、map 读取 `a[i]`、map 更新 `a[i := v]`、`ite(c, a, b)` 条件选择；位向量的算术按补码回绕；
- 比较：`< <= > >= == !=`（位向量按有符号数比较；`f32` 按 IEEE 语义：`< <= > >= ==` 遇 NaN 为假，`!=` 为真）；
- 布尔：`&& || !`、`true`、`false`、`==>`、`forall x: int :: P`、`exists x: int :: P`；bool 变量可以赋值、出现在布尔表达式里，布尔值之间的 `==` / `!=` 展开成等价；f32 的谓词 `isnan(e)` / `isinf(e)` / `isfinite(e)` / `samebits(a, b)`；
- 语句：赋值（int 与 bool）、map 元素赋值 `a[i] := e`、`if`、`while`（带 `invariant`，可选 `decreases`）、`assert`、`assume`、`havoc`、`skip`、`var`；
- 过程：多个 `procedure`（最后一个是入口）、`requires`、`ensures`、`modifies`、过程调用 `call r := f(a)`、全局变量、ensures 里的 `old(e)`；
- 未解释函数与公理：`function f(x: int): int;` 声明函数，`axiom forall x: int :: P;` 给出公理；函数要声明在使用它的过程之前，公理里的自由变量要显式用 forall 绑定；公理是每条 VC 的前提（`公理 ⇒ VC`），也进规约 hash；函数也可以带函数体 `function f(x: int): T { e }`，按宏展开（函数体只能引用参数、不能递归）；返回类型可以是 `bool`；
- 声明、作用域与类型检查；量词绑定变量不得与已声明变量重名。

表达式解析是统一的：括号里的内容先按完整表达式解析，再由外层上下文决定它是算术还是布尔，不靠异常回退。

尚未实现：

- 没写 `decreases` 的递归过程；`old` 出现在 ensures 之外。两者都直接报错。

语法向 Boogie 靠拢。核心验证链只有 Boogie++ 一条；Triton 与 Python 是降级到 Boogie++ 的前端。早期 IMP 原型（`pre/post/inv`）已删除。

### 2.2 领域扩展层

首个领域扩展是 **Triton 子集前端**（`triton/` 包，命令行 `--triton`）。选 Triton 而不是 CUDA 或 PTX，是因为内核本身就是 Python，可以用标准库 `ast` 解析，验证器不依赖 Triton；语义上 tile 是定长向量，逐 lane 符号化后就是一段标量程序。

支持：

- 参数：指针（默认按 `_ptr` 后缀识别，或用 `pointers:` 列出）、int 标量、`tl.constexpr` 常量（必须用 `const:` 给出具体值）；
- 语句：赋值、`if/else`、`tl.load`、`tl.store`、`tl.atomic_add`、`tl.where`、`pass`、`for k in range(...)`（必须给出 `invariant:` 提示；循环体内可以 `tl.store`，但地址和掩码不能依赖循环变量或循环里赋值的变量）、`tl.debug_barrier()`（把内核切成段；可以出现在内核体顶层、与 lane 无关的 `if` 分支里、循环次数与 lane 无关的循环里）；
- 表达式：`+ - *`、`//` 和 `%`（除数必须是正整数常量；按 Triton 的语义向零截断、余数与被除数同号，两边都是编译期常量时按 Python）、一元负号、比较、`and/or/not`、`tl.program_id(axis=0/1)`、`tl.arange(0, BLOCK)` 及其 `[:, None]` / `[None, :]` 下标（二维 tile）、`tl.full`、`tl.maximum` / `tl.minimum`、`tl.max` / `tl.min` / `tl.sum`（沿一条轴归约）；规约里可以用 `all(条件 for j in range(a, b))` / `any(...)` 写有界量词，用 `sum(p, a, b)` 表示 `p[a] + … + p[b-1]`；
- 其它内建：`tl.abs`、`tl.zeros` / `tl.zeros_like`、`tl.trans`（参数直接来自不带掩码的 `tl.load`）、`tl.dot`、`tl.cumsum` / `tl.sort` / `tl.flip`（结果按未解释函数建模）、`tl.exp` / `tl.log` / `tl.sqrt` / `tl.rsqrt` / `tl.sigmoid` / `tl.tanh` / `tl.erf` / `tl.sin` / `tl.cos` / `tl.floor` / `tl.ceil`（按未解释函数建模，只验证访存、竞争与覆盖性）；`tl.reshape` / `tl.view` 只支持形状不变；补维下标 `[:, None]` / `[None, :]` 也可以用在 `(k + tl.arange(0, BK))` 这样的一维表达式上；`range` 的步长可以是 `tl.constexpr` 参数；
- 元素类型：指针默认是 int，`dtype: <指针> = f32` 声明为 IEEE 754 单精度（`dtype: <标量> = f32` 声明浮点标量）；f32 支持 `+ - * /`、比较、`tl.where`、`tl.maximum` / `tl.minimum`（maxNum / minNum）、`tl.full`、`tl.atomic_add`；整数字面量可以提升，int 变量不能；浮点 tile 的 `tl.max` / `tl.min` 不支持；`overflow: f32` 为每个浮点运算的结果插入有限性断言；
- 规约写在内核 docstring 里：`requires` / `ensures` / `assumes` / `size` / `const` / `pointers` / `covers` / `tiles` / `overflow` / `invariant` / `disjoint` / `dtype` / `barrier`（每个 barrier 一行，说明这一段结束时内存满足什么），其中 `read(p, off)` 与 `old_read(p, off)` 表示读 `p + off` 处的元素；
- 同一个指针参数可以写多次（各次写入的地址要互不相同，覆盖性按各次写入的并集算）；旁条件按分支组合逐条路径生成（最多 16 条）；
- 二维内核的步长必须用 `const:` 固定，覆盖性需要 `covers:` 与 `tiles:`；
- `requires` 可以引用内核变量，但只能是第一次 `tl.load` 之前定义的那些；
- 循环里赋值的变量不能用在循环之后的地址或掩码里；循环体内读、循环外写同一个指针会被拒绝；
- `tl.atomic_add`：内存安全（越界、与非原子读写之间没有冲突）照常验证，原子操作的返回值不能出现在 `ensures` 里；功能规约 `read(p, i) == old_read(p, i) + atomic_sum(p, i)` 按顺序化验证：把 (pid, lane) 按固定顺序逐个执行一遍读-改-写，不变式 `mem[a] == mem__old[a] + __asum1(a, k)`，每步用 `assume` 的公理把 `__asum1` 展开一次（`__asum(a, k)` 是前 k 个 lane 的贡献之和，`__asum1` 是“展开一步”的版本）（目前只支持只用原子加写入、没有循环、一维 grid、恰好一个被写的 int 指针）；
- `tl.atomic_max` / `tl.atomic_min` / `tl.atomic_xchg` / `tl.atomic_cas`（int 指针）：只验证内存安全，没有功能规约；同种可交换的原子操作（加、max、min）之间不算冲突，不同种的原子操作之间、不可交换的原子操作（交换、比较交换）之间、与非原子读写之间要证地址不同；原子操作返回的旧值在逐 lane 过程里是 `havoc`（无约束），重放时换成当时内存里的值；
- 一个文件可以有多个内核：模块 docstring 的 `launch:` 声明启动顺序（分号分隔阶段，阶段内并发），并发阶段里一方写的缓冲区不能是另一方读或写的缓冲区，除非在文件级 `disjoint:` 里声明不重叠。
- `tl.debug_barrier` 分段：block 级同步（PTX 的 `bar.sync`），只保证同一个程序（block）里的 lane 都到齐，不同程序之间没有先后；跨程序的数据传递要拆成多个内核，用 `launch:` 声明先后。逐 lane 过程里每段各用一张内存图 `mem{k}` 与快照 `mem{k}__old`，`old_read` 读入口内存 `mem__entry`，barrier 处发出 `barrier;` 语句；同一段内的访存都要比，隔着 barrier 的访存只在不同程序的 lane 之间比。`barrier:` 行先在 barrier 前按逐 lane 结论 `assert`，再由抬升过程（本程序的 tile 是 `pid * 块长 + l`，逐个 l 取见证 lane，假设它的逐 lane 结论，推出不变式在 `pid * 块长 + l` 处成立；前提是这一段的写写不重叠与单独的块内覆盖性旁条件）变成“本程序的 tile 里每个地址都成立”的合取形式，以 `assume` 交给下一段。只支持一维 grid、不带 `tl.atomic_add` 的内核。并发结构在 `concurrency.py` 里显式化成先后顺序图（节点是访存与 barrier，边是程序顺序与 block 级同步），旁条件只为图上无序的冲突访问对生成。

第二个领域扩展是 **普通 Python 子集前端**（`pyfront/` 包，命令行 `--python`）：带类型标注的顶层 `def`，规约写在 docstring 里（`requires:` / `ensures:` / `invariant:` / `decreases:` / `overflow: int32` / `int64`）。`int` / `bool` 是标量；`list[int]` 是一张整数 map 加一个长度变量 `a__len`，按下标读写、按值传递、没有别名。函数调用按契约翻译成 `call`；`return` 只能在末尾；语句还包括链式赋值 `a = b = e` 与元组赋值 `a, b = b, a`（先求值右边，再从左到右赋值），内建 `min(a, b)` / `max(a, b)` / `abs(x)` 翻译成 `ite`；不支持浮点、异常、类、闭包、递归、生成器、推导式。失败时把反例代入执行轨迹定位到具体的语句行。

扩展不是新的验证逻辑。前端把领域构造降级成核心层的 Boogie++ 过程，核心验证器只处理降级后的程序。Ascend/TileLang 风格的 `kernel`/`tile` 语法仍是后续方向。

## 3. 语义约定

- 整数默认为数学整数，不模拟机器溢出；位向量类型按补码回绕；Triton 前端的 `overflow: int32` / `int64` 为每个算术结果插入范围断言，`overflow: f32` 插入有限性断言；
- f32 按 IEEE 754 单精度建模：`+ - * /` 就近舍入（roundTiesToEven），可以溢出成无穷或产生 NaN；`samebits(a, b)` 表示逐位相同；核心层 int 与 f32 不能混用（Triton 前端允许整数字面量提升，int 变量不行）；
- 验证部分正确性：若执行终止，则后条件成立；循环写了 `decreases` 时同时证明终止；
- map 更新按函数式语义理解：`a[i := v]` 产生一个新 map；
- `assert P` 要求证明 P；
- `assume P` 将 P 作为前提，属于必须人工审查的信任入口；
- `havoc x` 丢弃 x 的旧值，表示其后可取任意值；新变量名在后继公式里按“尚未出现”确定性选取，同一输入总是得到同一条 VC；
- 替换避免变量捕获：代入量词内部时，若被代入表达式的自由变量会被量词绑定，先给绑定变量改名；
- 真实硬件与 Boogie++ 模型之间的语义提取属于独立信任边界。

位向量模式已有 `bv8` / `bv16` / `bv32` / `bv64`；后续可加无符号位向量。浮点已有 `f32`；后续可加 `f64` 与误差界。

## 4. Triton 逐 lane 降级

以 `examples/triton/vector_add.py` 为例，内核体是：

```python
pid = tl.program_id(axis=0)
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offsets < n_elements
x = tl.load(x_ptr + offsets, mask=mask)
y = tl.load(y_ptr + offsets, mask=mask)
out = x + y
tl.store(out_ptr + offsets, out, mask=mask)
```

前端引入符号 `__pid0` 与符号 `__lane0`（`0 <= __lane0 < BLOCK_SIZE`），把每个 tile 值取成"第 `__lane0` 个元素"，内核体就降级成标量 Boogie++ 程序（布尔 tile 用 0/1 整数表示）：

```text
var pid: int;      pid := __pid0;
var offsets: int;  offsets := ((pid * 128) + __lane0);
var mask: int;
if ((offsets < n_elements)) { mask := 1; } else { mask := 0; }
assert ((mask == 1)) ==> (0 <= (x_ptr + offsets) - x_ptr && (x_ptr + offsets) - x_ptr < n_elements);
var __t1: int;
if ((mask == 1)) { __t1 := mem[(x_ptr + offsets)]; } else { __t1 := 0; }
var x: int;        x := __t1;
...
if ((mask == 1)) { mem[(out_ptr + offsets)] := out; }
```

二维 tile 用 `[:, None]` / `[None, :]` 标出轴，前端相应引入 `__pid1` 与 `__lane1`，tile 值取成"第 (`__lane0`, `__lane1`) 个元素"。每个值同时记下形状，运算和掩码按 NumPy 规则右对齐广播，形状对不上直接报错。

"所有 lane 合起来也对"由自动生成的旁条件保证，每条都是一个独立的 Boogie++ 过程：

1. **不重叠**：同一次写入里，任意两个不同的、掩码为真的 (pid, lane) 得到的地址不同（写入的地址和值都与某些 lane 无关时，这些 lane 写同一个地址、同一个值，按良性冗余处理）；
2. **覆盖性**：声明的输出地址空间里，每个地址都被某个掩码为真的 (pid, lane) 写到；
3. **读写独立**：其他 lane 的写入地址不等于本 lane 的读取地址（跨指针也算）；
4. **frame**：掩码为假的 lane 不改写该地址，作为逐 lane 过程的后条件自动生成。

一维内核的覆盖性用显式见证：偏移是“程序号 × 块长 + lane”时，取 `pid = min(i div BLOCK, 程序数 - 1)`、`lane = i - pid * BLOCK`，不需要存在量词。`vector_add` 的实际输出是：

```text
procedure add_kernel_cover_1(x_ptr: int, y_ptr: int, out_ptr: int, n_elements: int,
                            n_programs0: int, n_programs1: int, i: int)
  requires 0 <= i && i < n_elements;
  requires (n_elements <= (n_programs0 * 128));
  ...
{
  var __wp0: int;
  var __wl0: int;
  if (i < n_programs0 * 128) { __wp0 := i div 128; } else { __wp0 := n_programs0 - 1; }
  __wl0 := i - __wp0 * 128;
  assert 0 <= __wp0 && __wp0 < n_programs0 && 0 <= __wl0 && __wl0 < 128
         && (((__wp0 * 128) + __wl0) < n_elements)
         && (out_ptr + ((__wp0 * 128) + __wl0)) == out_ptr + (i);
}
```

偏移不是这种形式时（没有声明 `covers:` / `tiles:`，或 tile 偏移不规整），覆盖性退回存在量词形式 `ensures exists __pid0: int, __lane0: int :: …`，需要 `assumes` 给出 `n_elements <= n_programs0 * BLOCK_SIZE`。

二维内核的地址是两个轴的乘积。四个变量的存在量词 Z3 解不出来（实测默认策略以及 `qe`、`qe2` 等量词消去策略在 20 秒内全部超时），所以二维内核要另外用 `covers:` 声明输出地址空间、用 `tiles:` 说明每个坐标由哪条轴的 tile 偏移铺满，前端对每个坐标取同样的显式见证 `pid = min(c div A, 程序数 - 1)`、`lane = c - pid * A`：

```text
procedure add2d_kernel_cover_1(..., M: int, N: int, n_programs0: int, n_programs1: int, m: int, n: int)
  requires ((0 <= m) && (m < M) && (0 <= n) && (n < N));
  ...
{
  var __wp0: int;
  var __wl0: int;
  var __wp1: int;
  var __wl1: int;
  if (m < n_programs0 * 16) { __wp0 := m div 16; } else { __wp0 := n_programs0 - 1; }
  __wl0 := m - __wp0 * 16;
  if (n < n_programs1 * 16) { __wp1 := n div 16; } else { __wp1 := n_programs1 - 1; }
  __wl1 := n - __wp1 * 16;
  assert 0 <= __wp0 && __wp0 < n_programs0 && 0 <= __wp1 && __wp1 < n_programs1
         && 0 <= __wl0 && __wl0 < 16 && 0 <= __wl1 && __wl1 < 16
         && (((((__wp0 * 16) + __wl0) < M) && (((__wp1 * 16) + __wl1) < N)))
         && (out_ptr + (((__wp0 * 16) + __wl0) * 32) + ((__wp1 * 16) + __wl1)) == out_ptr + (((m * 32) + n));
}
```

只要"存在某个 (pid, lane) 写到坐标 c"，这个取法一定能取到，所以断言失败就是真的没覆盖到，反例里的坐标就是漏写的地址。`div` / `mod` 因此进入 Boogie++ 核心，除数限正整数常量，结果仍在线性整数算术内。

逐 lane 过程还会自动插入访存越界的 `assert`（前提是用 `size:` 声明了大小）。

失败反馈里的行号是内核源码行号：翻译时给每条生成的语句记下对应的内核语句行号，旁条件过程整体映射到对应的 `tl.store` / `tl.load`。逐 lane 过程失败时，把反例代入执行轨迹（赋值、if、访存断言）具体算一遍，找出第一条不成立的访存断言；数组模型按 Z3 打印的文本解析，解析不出来的不定位，退回到 `tl.store` 的行号。

循环翻译成 Boogie++ 的 `while`，不变式来自 docstring 的 `invariant:` 行。前端另外自动补进几类在循环里不变的事实：循环之前定义且循环里不改写的变量的定义式、循环体不改写的前条件、布尔 tile 的 0/1 范围，以及循环体写内存时 `disjoint:` 声明的区间不重叠。旁条件按路径把循环体重放一遍：循环里地址和掩码不随迭代变化的读取按普通读取参与旁条件，地址随迭代变化的读取不参与（这样的指针不能再被写入），循环体内可以有 `tl.store`，但地址和掩码不能依赖循环变量或循环里赋值的变量，循环里赋值的变量也不能用在循环之后的地址或掩码里。

同一元素类型的指针共用一张内存图（int 用 `mem`，f32 用 `memf`），地址是绝对地址，所以指针之间是否重叠由地址决定，不再假设“不同指针指向互不重叠的内存”。`disjoint:` 声明的指针对按区间不重叠处理，这是人给的前提；没声明的指针对按可能重叠处理，跨指针的读写独立与写写不重叠也生成旁条件，证不出来就拒收。原地操作可以写 `assumes: out_ptr == x_ptr`。

不在证明范围内：`disjoint:` 声明的指针区间不重叠（人给的前提）；Triton 编译器把内核编译成 PTX 的正确性；二维内核的步长是 `const:` 固定的具体值（符号步长下地址是非线性约束）。

## 5. wp 与验证条件

核心规则：

| 语句 | wp(语句, Q) |
|---|---|
| `skip` | Q |
| `x := e` | Q[e/x] |
| `assert P` | P ∧ Q |
| `assume P` | P ⇒ Q |
| `if b then S1 else S2` | (b ⇒ wp(S1,Q)) ∧ (¬b ⇒ wp(S2,Q)) |
| `a[i] := e` | Q[a[i := e]/a] |
| 语句序列 S1;S2 | wp(S1, wp(S2,Q)) |
| `call r := f(a)` | Pre_f[a] ∧ ∀ g', r' :: (Post_f[a, g'/g, r'/r] ⇒ Q[g'/g, r'/r])，g 是 f 的 modifies |

while 必须提供不变式 I：

- 入口：前条件推出进入循环时 I 成立；
- 保持：I ∧ 循环条件 ⇒ wp(循环体, I)；
- 退出：I ∧ ¬循环条件 ⇒ 后续后条件。

嵌套在别的循环或 `if` 分支里的循环，后两条的前提还带上到达这个循环时成立的外层循环不变式与条件、外层分支的条件、之前的 `assume` / `assert`；赋值把上下文里的旧值改名为新变量并记下新值，havoc、调用、分支有差异时丢掉相关结论，循环之后并上不变式与循环条件的否定。

过程默认验证部分正确性。循环后面写了 `decreases e`（终止度量，int 表达式）就再加两条 VC：度量非负（I ∧ 循环条件 ⇒ e ≥ 0）与严格下降（I ∧ 循环条件 ⇒ wp(循环体, e < e₀)，e₀ 用新变量记下这一轮开始时的 e）；循环体里嵌着的循环在“下降”这个后条件下的退出 VC 也要收进来。递归过程必须写 `decreases e`（只引用它的参数，int 表达式）：每个递归调用处（直接或间接）再加一条 VC——上下文 ∧ 本过程的前条件 ∧ 被调用过程的前条件（按实参）⇒ 被调用过程的度量（按实参）< 本过程的度量。

规约空洞检查（`vcgen.vacuity_checks`、`verify.vacuity_warnings`、`solver.check_satisfiable`）：每条检查是一个“应该可满足”的式子——过程的前条件；每个循环的不变式本身、不变式 ∧ 到达它的路径条件（循环可达）、不变式 ∧ 循环条件（循环体可执行）、不变式 ∧ ¬循环条件（循环可退出）。不可满足的地方作为警告报出，不影响结论；同一个循环里粗一级的检查不可满足时不再报细一级的；求解器判不了的（unknown）不报。

含 f32 的过程按顶层合取项把 VC 拆开（`Imp(c, A ∧ B)` 拆成 `Imp(c, A) ∧ Imp(c, B)`，再取顶层合取项），并先做常量折叠：浮点理论下 Z3 对大公式会超时。

公理是每条 VC 的前提：`公理₁ ∧ … ∧ 公理ₙ ⇒ VC`。递归公理要写成“只展开一步”的形式：递归出现的位置用另一个未解释函数，循环体里 `assume` 桥接等式把两者在用到的那个参数上接起来；否则求解器会沿着递归无限实例化而超时。

## 6. 求解与结果

每条 VC 翻译成 SMT-LIB，检查其否定：

- `unsat`：VC 有效，通过；
- `sat`：存在反例，提取模型；
- `unknown` 或超时：不能确认，按拒收处理。

VC 中的变量是全程量化的，因此反例可能落在不可达状态。找到反例后，求解器可附加程序前条件再解一次，使反例尽量对应合法输入；该优化不改变原 VC 的判定。

含浮点的 VC 超时后换策略和随机种子再试（默认求解器在浮点公式上时快时慢）。ensures 里读“没被写、且与所有被写指针声明了不重叠”的 f32 指针时，读只读视图 `memf_r`（等于写之前的 `memf`），避免 Z3 在“读-写-读”上反复实例化数组公理。

反例需要映射回：

- 源码位置（Boogie++ 行号；Triton / Python 换回源码行号）；
- 失败 VC 类型（核心层是入口 / 保持 / 退出 / 终止度量；前端定位到具体断言时标成 assert 或 overflow）；
- 对应规约（写在 VC 的描述里，报告没有单独的字段）；
- 变量赋值。

## 7. 结构化输出与 agent 接口

验证结果使用 JSON（`--json`），CLI 文本只是其展示形式。实际输出：

```json
{
  "status": "FAIL",
  "unreachable": 0,
  "warnings": [],
  "spec_version": "sha256:...",
  "source_version": "sha256:...",
  "spec_locked": false,
  "spec_matches_lock": null,
  "results": [
    {
      "vc_kind": "exit",
      "description": "退出循环后由不变式推出后续后条件",
      "line": 9,
      "status": "invalid",
      "counterexample": {"i": 1, "n": 0, "y": 2},
      "precondition_satisfied": true,
      "reason": null
    }
  ]
}
```

上面是 `examples/boogie/offbyone.bpl` 的实际输出（hash 缩写；`results` 里还有两条有效的 VC，这里略去）。`spec_version` 只覆盖对外规约，`source_version` 覆盖整个源文件；`precondition_satisfied` 说明反例是否满足前条件（为假时该反例可能是不可达状态），`unreachable` 是这类失败的条数，`warnings` 是规约空洞。

修复闭环由 `boogiefv.agent_loop` 实现：规约先由人 `lock`，然后循环"验证 → 把失败项整理成反馈 → agent 交补丁 → 比对规约 hash → 再验证"。改动规约的补丁直接退回，源文件不动，并把"你改了规约"作为反馈交还；累计两次被退回或轮数用尽就停下交给人。只有全部通过才写回源文件。agent 是可插拔的：`manual`（人改文件后回车）、`scripted`（预设补丁，用于测试和演示）。

agent 只允许修改：

- 实现语句；
- 内部循环不变式与终止度量；
- 不改变对外契约的证明提示。

agent 不得修改：

- 已锁定的前后条件与函数契约；
- 人工确认的假设、公理和硬件模型；
- 用于绕过证明的新增 `assume`。

规约需要变更时，agent 的补丁会被退回并附上“你改了规约”；由人修改规约并重新 `lock`。最终验证报告绑定规约版本或 hash。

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

现有 548 个单元测试覆盖：

- 绝对值、线性循环、非线性平方等正确程序；
- bool 变量的赋值、条件、循环条件、相等与 havoc；bool 参与算术、与整数比较、int 当布尔值用被拒绝；括号里算术与布尔混用的各种组合；
- `div` / `mod` 及其除数限制；
- 四种宽度位向量的回绕、有符号比较、map，以及与 int 混用、字面量越界、宽度不一致被拒绝；Triton 的 `overflow: int32` 范围检查；
- off-by-one 和 assert 违反的失败路径；
- 反例满足前条件且确实违反 VC；
- 括号里算术与布尔混用的解析；
- while 缺少不变式时拒绝；
- skip；
- 未声明变量、bool 赋值、不支持的 map 类型、量词变量遮蔽的拒绝；
- 多过程：调用按契约验证，被调用过程写错在它自己的 VC 上失败，入口只看到契约；全局变量、`modifies`、`old`；缺 `modifies`、没写 `decreases` 的递归、`old` 位置不对、实参或返回值个数不对被拒绝；递归过程（直接与间接、度量不下降）按 `decreases` 的 VC 验证；
- JSON schema、源码行号、规约 hash 和反例前条件标注；
- map 读写与 frame 性质、嵌套 map 更新；
- 循环 + 量词不变式（数组填充）及其写错值时的反例；
- `exists` 量词、替换避免变量捕获、`havoc` 新名字的确定性；
- Triton 前端：vector add / scale / relu / 原地加法验证通过，运算符写错与无掩码越界被拒收，不支持的语法（整数 `/` 除法、符号除数、缺 `const`、同一路径两次写、缺 `tl.arange`、未知函数）报错；内核体分支、按分支只写一部分、二维 tile 验证通过。
- 二维 tile：add2d / transpose 验证通过，一维 grid 配二维 tile 验证通过；列区间重叠被不重叠与覆盖性旁条件拒收；裸 `tl.arange`、形状对不上、不支持的下标、缺 `covers` / `tiles`、符号除数报错。
- 循环：maxpool1d 验证通过（循环的入口、保持、退出三条 VC，另有两条旁条件 VC）；循环体内写入（loop_store）验证通过，地址依赖循环变量、循环内读过的指针（地址随迭代变化）又被写、循环内外各写一次都被拒绝；循环里地址不随迭代变化的读取进旁条件，与循环之前别的 lane 的写入撞地址时被拒收；循环次数写错在退出 VC 上失败；缺不变式、循环变量被赋值、步长非正整数常量、边界依赖循环里会变的量、多个循环没写明循环变量都被拒绝；`all` / `any` 生成式的误用被拒绝。
- 内建归约：`tl.max` / `tl.min` 展开成带量词不变式的循环，tile_max 验证通过；换成 `tl.min` 在退出 VC 上失败；输入带掩码、不是直接来自 `tl.load`、axis 越界或非常量、tile 值加下标都被拒绝；归约后写回一行的冗余写入按良性处理，同一地址写入不同的值被判为冲突；每个程序写一个标量（`tiles:` 提示里没有 lane）验证通过。
- 未解释函数与公理：循环累加等于 `sum(a, 0, n)` 验证通过；累加写错在保持 VC 上失败；去掉公理后失败；被调用过程与调用方都能用函数；未声明的函数、参数个数或类型不对、返回 bool、公理里有自由变量、函数声明在使用之后、重名被拒绝；规约 hash 覆盖函数与公理。
- `tl.sum`：row_sum / blocksum 验证通过；多加了 1、后条件写成另一段的和都不通过；lane 步长不是 1、输入带掩码、`sum` 的参数不对被拒绝；f32 的行求和验证通过，少算一列、用 `==` 比较都不通过，浮点 tile 的 `tl.max` 被拒绝。
- 终止度量 `decreases`：带度量的循环验证通过；度量不下降、可能为负、类型不是 int 被拒绝；不写度量时只证部分正确性；外层循环的下降条件经过内层循环时要用内层循环的退出 VC；Python 前端 `while` 的 `decreases:` 与 `for` 的自动度量。
- 循环 VC 的前提：过期的分支条件、外层循环不变式、havoc、调用之后的事实不再当前提（各有一个会被错误证过的程序）；之前的 `assume` / `assert`、循环退出的事实、赋值前的旧值可以用。
- barrier 分段：两段内核（two_phase）验证通过，第二段读同一个程序里别的 lane 写的地址不生成读写独立旁条件，读别的程序写的地址被跨程序的读写独立旁条件拒收；缺 barrier 被读写独立旁条件拒收；`barrier:` 不变式写错在 barrier 前被拒收并定位，第二段读错地址被拒收；`barrier:` 进规约 hash；分支条件或循环次数随 lane 变、分支条件依赖读进来的值的 barrier 被拒绝，`barrier:` 行数不对、不变式引用读进来的值或读的不是本 lane 写的地址被拒绝；barrier 在与 lane 无关的分支里（branch_barrier）、循环体里（loop_barrier）、二维 grid、写入偏移不是“程序号 * 块长 + lane”、与 `tl.atomic_add` 混用（只查内存安全）验证通过；重放按程序、按段推进（三种调度结果一致），不变式写错时重放报断言失败，缺 barrier 或跨程序传递时结果依赖调度；穷举交错同一个程序里有 barrier 时 1 种结果、没有时 2 种，跨程序互相读时 2 种；`barrier;` 语句在解释器里让出、验证时不起作用，有界量词逐个求值；求不了的量词在前条件里按假设成立、在断言和后条件里记为未检查。
- 并发层：先后顺序图的节点与边；程序顺序只在同一个 lane 上成立，barrier 隔开的阶段只在同一个程序里的 lane 之间有序，不同程序之间无序，同一阶段的访存互相无序；竞态义务的组成与旁条件按哪种 lane 关系生成；所有示例上“同一个程序里无序 ⇔ 同一阶段，不同程序之间一律无序”；旁条件过程里注明无序的访问对以及是否只在不同程序之间。
- 规约空洞：前条件自相矛盾、循环不变式自相矛盾、循环不可达、循环体不可达、循环不会退出各有一个用例，正常的程序没有警告；Triton 前端（不可达分支里的循环）与 Python 前端（`grow_forever.py` 被标出）各一例。
- 标志与锁：`release:` 行验证置位之前写的内容对等待方可见；`alias:` 与 `launch:` 支持跨内核的标志同步；`locks:` 检查锁的获取与释放成对、临界区里不等待。

- 锁不变式：入口时成立是前提，每次获取锁时受保护的数据换成任意满足它的状态，释放之前断言；两个 lane 各自加一、计数不超过 1 的例子不通过；临界区外访问受保护的指针、把它写进 ensures 被拒绝。
- 集合通信算子：all_reduce（add / max / min）、broadcast、all_gather、reduce_scatter 的契约把前一个内核的后条件带给之后的内核；不加算子、后条件写错、算子之后缓冲区又被改写都不通过；rank 数上界、种类、归约运算、f32 缓冲区、算子前有多个内核被拒绝。与内核同阶段并发时，内核不能访问算子写入的缓冲区。
- P2P：按 rank 各翻译一份，环形交换（put → signal → wait → 读）验证通过；写错数据、不等标志就读（跨 rank 数据竞争）、等错 rank 的标志（死锁检查）、入口时标志可能已置位都不通过；先等后置位被拒收（跨 rank 等待成环）；get（读别的 rank 的对称缓冲区）与对方的本地写之间没有隔着标志时不通过；置位与等待的语义、对称缓冲区声明、`symm_at` 指向自己或非常量 rank、与集合通信算子同用都被拒绝。
- 融合算子：2 个与 3 个 rank 的环形 all-reduce（reduce-scatter 轮 + all-gather 轮）验证通过，后条件是每个 rank 的输出等于所有 rank 的输入之和；all-gather 轮多加一次输入、少一轮、缺置位（死锁检查）、缺等待、初始化将要收到的块（跨 rank 数据竞争）、后条件漏一个 rank、release: 行写弱都不通过；规约里引用别的 rank 的内存要求声明 symmetric:，rank 必须是常量。
- 命令行 JSON 协议（通过、失败、拒收、规约锁定被破坏、内部错误各自的结构与退出码）；bool 函数与函数定义（宏展开、不能递归、函数体不能引用参数以外的变量）；新增内建（数学函数、`tl.abs`、`tl.zeros`、`tl.dot`、`tl.trans`、表达式补维、constexpr 步长）；同一指针多次写入（RoPE 式两次写、循环里与循环外各写一次、重叠被拒收）。
- 原子操作：返回的旧值按无约束变量验证；同种可交换的原子操作（加、max、min）命中同一地址不算冲突，不同种、不可交换的（交换、比较交换）算冲突并被拒收；验证报告里标注数据竞争检查；重放时旧值取当时内存里的值。
- TensorLean bug 模式的最小复现（`examples/tensorlean/`）：尾块写进下一组、缓存槽位写溢出、布局算错越界、输出没写到、-inf 相减得 NaN，带 bug 的全部被拒收、修好的全部通过；不终止的 Python 函数不写 `decreases` 时按部分正确性判 PASS，写了就被拒收（`bugs/cases/infinite_loop/`）。
- 普通 Python 子集：12 个示例（分支、列表与 `append`、`for` / `while`、函数调用、bool 返回值、`sum` 规约）验证通过或按预期被拒收；`assert` 不成立、溢出、下标越界定位到语句行；缺循环不变式时退出 VC 失败；`min` / `max` / `abs`（代码与规约里）、链式与元组赋值验证通过或按预期被拒收；五十多种不支持的语法被拒绝；规约 hash 只覆盖 docstring（不含 `invariant:` / `decreases:`）。
- 原子加的功能规约：顺序化的整核过程验证通过；不写 `atomic_sum` 时只验证内存安全；规约形式不对、贡献依赖前一次原子加的返回值、内核里还有 `tl.store`、浮点指针、没声明 `size`、读写指针没声明不重叠都被拒绝。
- ite：条件选择、ite 条件里的 `old` 与 bool 变量、循环与 map 里的 ite、f32 的 ite；分支类型不一致或条件不是布尔值被拒绝。
- f32：核心层的字面量、算术、比较、NaN / 无穷谓词、`samebits`、map、循环、过程调用与 `old`；字面量按单精度舍入（2^24 + 1 舍入回 2^24）、舍入破坏精确等式、溢出成无穷、NaN 使 `==` 不成立；int 与 f32 混用、`/` 用在 int 上、`div` 用在 f32 上被拒绝。Triton 前端：clamp / add_f32 / relu_f32 验证通过；去掉输入范围后报“浮点运算结果不是有限值”并定位到 `tl.store`；maxNum 忽略单个 NaN、两个 NaN 时结果仍是 NaN；整数字面量提升；浮点值写入 int 指针、浮点地址偏移、int 标量与浮点混用、浮点 tile 归约、`dtype` 写错被拒绝。
- 多内核：`launch:` 的阶段与并发、`disjoint:` 的文件级声明；并发内核读写同一缓冲区被拒收并列出全部冲突；内核自己的错误照常被检出。
- 指针重叠：同一元素类型的指针共用一张内存图（int 用 `mem`，f32 用 `memf`）；未声明 `disjoint:` 的指针对按可能重叠处理并生成跨指针旁条件（错位重叠的拷贝被拒收）；声明 `disjoint:`、或用 `assumes` 说明两个指针同基址后通过。
- 具体解释器与调度器：欧几里得 `div` / `mod`、循环、map 更新、断言失败继续执行、前条件与后条件、bool 与 `ite`、f32 舍入（0.1 * 0.1 ≠ 0.01）、过程调用与 `old`、量词记为未检查、步数上限、每次访存前让出；调度器在触发数据上按 `sequential` / `reverse` / `interleaved` / 自定义 `order` 执行：写-写冲突正序逆序结果不同、非原子 scatter 交错时丢更新、`tl.atomic_add` 任何调度下不丢更新、越界与 NaN 在触发数据上断言失败、Python 入口函数重放、不终止的函数超过步数上限。
- bug 分类体系（`bugs/`）：43 个节点、27 个叶子、22 个样例；结构检查（id 唯一、父节点存在、无环、样例都被引用、预期结论合法）；每个样例的静态结论与重放结论都符合 `case.json` 的预期；修好的版本全部通过；漏检的样例正好是登记在案的两类。
- 有界模型检测（`explore.py`）：DPOR 穷举交错——非原子 scatter 穷举出 3 种结果、原子加只有 1 种；写不同地址的 lane 只探索一条执行；约简后与不约简的最终状态集合一致（固定样例与 24 个随机小内核）。
- 可视化前端（`bugs/viewer/`）：前端脚本里不出现任何分类标题、节点 id、样例 id 或样例标题；本地服务的 `/api/meta` 与 `/api/check/<id>`、静态文件、路径穿越被拒；前端数据建模用 `node --test` 测（建模、布局无重叠、代码差异、状态对比、高亮转义、结论文字与色调）。
- 数据依赖地址：gather 验证通过；非原子 scatter 被三条旁条件拒收；失败 VC 的行号是内核源码行号，越界定位到具体的 `tl.load`；反例里的 map 变量是结构化的 `{else, 下标: 值}`（由核心层的 map 反例测试覆盖）。

### GPU 对照测试

`tools/gpu_diff.py` 在真实 GPU 上运行 `examples/triton/` 的内核，与纯 Python 参考实现比对，验证"验证结论与实际执行一致"：验证通过的内核应当与参考一致，被拒收的内核应当真的出错。它只在带 GPU 的环境里运行，验证器本身不依赖它。

最近一次结果（triton 3.9.0，一维 n ∈ {0, 1, 127, 128, 129, 1000}，tile_max / row_sum 用 M ∈ {16, 32}，blocksum 用 n ∈ {0, 128, 256, 1024}，二维 9 种 M×N，共 137 组，输出见 `docs/gpu-diff-output.txt`）：

- `vector_add`、`scale`、`relu`、`inplace_add`：全部一致，掩码外的哨兵元素未被改写；
- `divmod`：负数的 `//` 与 `%` 按 C 的语义（向零截断、余数与被除数同号），与参考一致；
- `vector_add_bug`：n ≥ 1 时与参考不符；
- `oob`：n 不是 128 的整数倍时改写了边界外的哨兵元素（测试时多分配了 256 个元素，避免真的踩到未分配显存）；
- `scatter_add`：两个 lane 命中同一个下标时丢更新，与顺序参考不符；
- `add2d`、`transpose`：全部一致；
- `add2d_bug`：每行覆盖 `ceil(N / 16) + 15` 列，漏写个数 `M × max(0, N − 该值)` 与 GPU 输出逐项吻合（N ≤ 17 时错误不显现）；
- `gather`、`vector_add_ovf`、`maxpool1d`、`loop_store`、`atomic_scatter_add`、`multi_kernel`、`tile_max`：全部一致；
- `clamp`、`add_f32`、`relu_f32`（f32，与 numpy 的 float32 参考值比对）：全部一致；
- `row_sum`、`blocksum`（`tl.sum`）：全部一致；

### 变异测试

`tools/mutate.py` 给验证通过的内核注入实现错误，规约不动，逐个跑验证器；`--gpu` 时漏过的变异体再在 GPU 上与参考实现比对。最近一次：340 个变异体，264 个拒收、68 个前端拒绝、8 个漏过（均为等价变异体，GPU 上 0 处不符），输出见 `docs/mutation-output.txt`。`atomic_scatter_add` 的功能规约里每个 lane 的贡献取自内核的原子加语句，规约不独立于实现，不在这项统计里。

### 后续 benchmark

- 无循环的正确/错误程序；
- 线性不变式循环；
- 数组清零、拷贝、向量加法；
- 分块覆盖、尾块和越界；
- 非线性、量词和 unknown 案例；
- int32/int64 溢出与简单浮点案例（可选扩展）；
- KernelBench Level 1 原题的 dsh 对照实验：纯 dsh 与接入交付闸门两组，正确性与加速比用官方判分，另记轮数与规约强度。第一批已跑（16 道题 × 两组 × 1 个种子）：两组的正确率没有差别，见 REPORT 第 6.8 节与 `docs/demos/06-kernelbench-eval.md`。

评估指标：验证结论正确率、agent 修复轮数、有无结构化反例的修复对比、unknown 比例、运行时间。

官方 Boogie 可作为可选对照后端，对同一批核心程序比较结论和性能。

## 10. 计划目录

```text
src/boogiefv/       解析、AST、语义检查、VC 生成、求解、具体执行与 CLI（含 triton/、pyfront/ 两个前端）
examples/           示例程序
bugs/               bug 分类体系：taxonomy.json 与各样例（带 bug 的代码、修好的代码、触发数据）
  viewer/           可视化前端（静态页面，不含写死的数据）
tests/              单元测试
tools/              GPU 对照测试、变异测试、分类体系运行器
docs/               设计说明与演示输出
.github/workflows/  自动测试
```

早期 IMP 原型已删除；核心验证链只有 Boogie++ 一条，Triton 与 Python 是降级到它的前端。

## 11. 并发与同步的后续路线

现在的做法是"证明没有冲突访问"：逐 lane 过程在初始内存上验证，四条旁条件（不重叠、覆盖性、读写独立、frame）保证结果与调度无关。它是 rely-guarantee 在 R = 恒等 时的特例：每个 lane 假设别的 lane 不改自己读写的地址，旁条件证的就是别的 lane 的每一步都在这个假设里。

推广的方向，按代价从低到高：

1. **barrier 分段**（GPUVerify 式）：第一版已实现（见第 2 节）：`tl.debug_barrier` 把内核切成段（只能在内核体顶层），每段各用一张内存图，同一段内和跨程序的访问都要比；`barrier:` 行给出这一段结束时的内存事实，先按逐 lane 结论验证，再结合这一段的不重叠与块内覆盖性抬升成本程序 tile 里每个地址都成立的形式交给下一段。分支或循环里的 barrier（要求分支条件、循环次数与 lane 无关）、二维 grid、与 `tl.atomic_add` 混用（只查内存安全）都已支持。
2. **rely-guarantee**：给逐 lane 过程加 rely / guarantee 两个二元关系，每条断言加"在 R 下稳定"的检查。
3. **权限加共享区域协议**（并发分离逻辑，Viper 式）：内存模型带每地址权限，共享区域带不变式和协议；锁、原子操作、barrier 都按协议转移权限。
4. **有界模型检测**：`explore.py` 已实现 lane 级的 DPOR：每个 lane 是协程，每次访存前都可以让给别的 lane，只探索两次访存相关（同一地址且至少一个写）的交错，每条执行从头重放。带 barrier 的内核按段推进；弱内存模型还不在里面。
5. **终止性与死锁**：循环的终止性已支持（`decreases`）；标志上的自旋等待已做死锁检查（等待它的 lane 都有一个排名更小的 lane 先置位）；`lock_invariant:` 验证锁保护的数据，集合通信算子（`collective:` / `ranks:`）当契约，P2P（`symmetric:` / `triton_dist.*`）按 rank 展开并检查跨 rank 的死锁与数据竞争；fence 本身还没有。
6. **多 GPU 通信**：第一阶段已实现（集合通信算子当契约，`collective:` / `ranks:`）；第二阶段 P2P 已实现（对称内存上的 put / get 与 signal / wait）；第三阶段融合算子已实现（一个内核里的多轮环形 all-reduce）；异步任务（`tl.async_task`）与 `multimem` 指令还没有。远期：把集合通信当契约（每个 rank 一张内存图；all-reduce 的规约要写明归约顺序，浮点加法不满足结合律），或者验证 ring / tree 实现本身（远程内存、系统作用域的 release/acquire、轮次不变式），或者对小规模 rank 数做模型检测。
