# BoogieFV

**基于 SMT 求解器与自研 Boogie++ 语言的代码形式化检验工具，支持 Coding Agent 修复闭环。**

北京大学软件分析技术（Software Analysis）课程自选项目（2026 秋）。

| 文档 | 内容 |
|---|---|
| [REPORT.md](REPORT.md) | 项目报告：问题、方法、实现、评估、信任边界、后续工作 |
| [docs/demos/](docs/demos/README.md) | 六个演示，每个都是可以照着敲的命令和真实输出 |
| [docs/design.md](docs/design.md) | 设计说明：语言分层、逐 lane 降级、验证条件、模块边界 |
| [tools/dsh/README.md](tools/dsh/README.md) | DeepSeek Harness 插件：交付闸门与观测面板 |

BoogieFV 用自研的 **Boogie++** 语言描述带规约的通用程序。Boogie++ 继承 Boogie 的核心语法，带可插拔的领域扩展；第一个扩展是 Triton 子集前端（内核按逐 lane 降级，自动生成不重叠、覆盖性、读写独立、frame 四类旁条件），第二个是普通 Python 子集前端。解析、程序分析、最弱前置条件（wp）计算、验证条件生成、SMT 求解与反例回译都是自己实现的，验证器接进了代码智能体的修复循环。

## 快速上手

```bash
uv sync
uv run boogiefv --triton examples/triton/vector_add.py       # 正确的内核：PASS
uv run boogiefv --triton examples/triton/vector_add_bug.py   # 写错的内核：FAIL，给出反例
```

`vector_add.py` 的规约写在内核的 docstring 里，核心是一行 `ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(y_ptr, offsets)`。验证器对每条验证条件各报一行：

```
[PASS]    VC1（entry，第 17 行）[add_kernel_lane] 前条件推出程序的 wp（含最内层不变式入口）
[PASS]    VC2（entry，第 23 行）[add_kernel_disjoint_1] 数据竞争检查（写–写）：第 23 行写 out_ptr 与 第 23 行写 out_ptr 在不同的 lane 之间无序，地址必须不同
[PASS]    VC3（entry，第 23 行）[add_kernel_cover_1] 覆盖性检查：out_ptr 的每个地址都被某个 lane 写到
…
结论: PASS —— 所有验证条件恒真，程序满足规约（部分正确性）。
```

第一行是内核体本身，后三类是验证器自己加的旁条件。完整解读见 [演示 1](docs/demos/01-first-verification.md)。

其它入口：

```bash
uv run boogiefv examples/boogie/offbyone.bpl                  # 直接验证 Boogie++ 程序
uv run boogiefv --python examples/python/sum_to.py            # 普通 Python 函数
uv run boogiefv lock --triton examples/triton/vector_add.py   # 锁定规约
uv run python -m unittest discover -s tests -q                 # 跑测试
```

## 演示

| 演示 | 看什么 |
|---|---|
| [1. 第一次验证](docs/demos/01-first-verification.md) | 正确的内核通过；写错的、越界的内核被拒收并给出反例 |
| [2. 写规约、锁定规约](docs/demos/02-spec-and-lock.md) | 规约行怎么写；锁定之后改规约会被拒收 |
| [3. 并发：barrier、标志、锁](docs/demos/03-concurrency.md) | 缺 barrier 的数据竞争、互相等待的死锁、锁不变式 |
| [4. 多 GPU](docs/demos/04-multi-gpu.md) | 集合通信当契约、P2P 环形交换、环形 all-reduce，以及真机结果 |
| [5. 交付闸门](docs/demos/05-dsh-gate.md) | 在 dsh 里跑一遍闸门；规约没锁不验证、空洞规约锁不上、模型改不动锁文件 |
| [6. 闭环评估](docs/demos/06-kernelbench-eval.md) | KernelBench 对照实验：纯 dsh 与接入闸门两组 |

## 项目目标

让 agent 生成的代码必须通过形式化验证才能被接受：

1. 人确认程序应满足的对外规约；
2. 规约确认后锁定，agent 不得自行修改；
3. agent 生成或修复实现，并可调整内部循环不变式；
4. 工具自动完成领域扩展降级、验证条件生成和 Z3 求解；
5. 失败时返回失败规约、反例输入和源码位置；unknown 或超时按拒收处理。

人主要审查规约是否正确，而不是逐行审 agent 生成的实现。

## 验证流程

```text
人的需求
   ↓
agent 起草规约（写进 Triton 内核 / Python 函数的 docstring）
   ↓                                                  ← 尚无实现
人确认，lock 规约 hash
   ↓                                                  ← speclock.py
agent 写或改实现（Triton 内核 / Python 函数）
   ↓                                                  ← agent 在外部；闭环由 agent_loop.py 驱动
前端把源码和规约翻译成 Boogie++ 过程
   （Triton：逐 lane 过程 + 不重叠、覆盖性、读写独立、frame 旁条件；
     并发结构先在 triton/concurrency.py 里画成先后顺序图，旁条件只为图上无序的访问对生成；
     Python：每个函数一条过程）
   ↓                                                  ← triton/ pyfront/
Boogie++ 解析器、声明与类型检查
   ↓                                                  ← parser.py boogie_parser.py semantic.py
自研 wp / VC 生成器
   ↓                                                  ← vcgen.py
SMT-LIB → Z3
   ├─ unsat：通过
   ├─ sat：返回反例与源码位置
   └─ unknown / 超时：拒收
   ↓                                                  ← solver.py
结构化反馈给 agent；agent 修实现或内部不变式（规约 hash 对不上则直接拒收）
                                                      ← verify.py agent_loop.py
```

每一格右边的 `←` 后面是实现它的模块（`src/boogiefv/` 下），`tests/test_docs.py` 会检查这些模块存在。

几点说明：

- 规约不是单独的 Boogie++ 文件。Triton 和 Python 的规约都写在源码的 docstring 里，由前端和实现一起翻译成 Boogie++；直接写 Boogie++ 程序时，规约就是 `requires` / `ensures` 子句。
- Boogie++ 程序也可以直接作为输入（`boogiefv foo.bpl`），`examples/boogie/` 下的例子都是这样写的。
- 修复闭环 `boogiefv.agent_loop` 接的是 Triton 内核和 Boogie++ 程序两种输入，Python 前端还没接进去。
- 还没实现的两步：“agent 从自然语言起草规约”（现在的闭环里规约由人写，agent 只改实现），以及 CFG、数据流分析、候选不变式等预分析（见 docs/design.md 第 8 节）。
- 官方 Boogie 只用于语义参考和可选的差分对照，不代替主验证流程。

## Triton 子集前端

`--triton` 模式下输入是一个 `@triton.jit` 内核。前端用 Python 标准库 `ast` 解析，不依赖 Triton 本身。

### 规约怎么写

规约写在内核的 docstring 里，以 `triton-fv` 开头，每行一个键：

| 行 | 意思 |
|---|---|
| `const: BLOCK = 128` | constexpr 参数取这个值（覆盖性证明需要具体块长） |
| `size: x_ptr = n_elements` | 缓冲区长度；每次访存的下标要落在 `[x_ptr, x_ptr + n_elements)` 内 |
| `disjoint: x_ptr out_ptr` | 这两个缓冲区不重叠。这是人给的前提 |
| `assumes: n_elements >= 0` | 前提，验证器假定它成立 |
| `requires: …` | 入口处要求；可以引用第一次读内存之前定义的内核变量 |
| `ensures: …` | 结束时保证；`read(p, off)` 读此刻的内存，`old_read(p, off)` 读入口时的内存 |
| `invariant: …`、`decreases: …` | 循环不变式与终止度量；证明提示，不进规约 hash |
| `overflow: int32`、`dtype: x_ptr = f32` | 溢出检查、指针的元素类型 |
| `covers:`、`tiles:` | 二维内核的输出地址空间 |
| `barrier:`、`release:` | 每个 `tl.debug_barrier()` 一行、每处标志置位一行 |
| `locks:`、`lock_invariant:` | 互斥锁与它保护的数据的不变式 |

一个完整的例子：

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """triton-fv
    const: BLOCK_SIZE = 128
    size: x_ptr = n_elements
    size: y_ptr = n_elements
    size: out_ptr = n_elements
    disjoint: x_ptr y_ptr out_ptr
    assumes: n_elements >= 0
    assumes: n_elements <= n_programs0 * 128
    ensures: not mask or read(out_ptr, offsets) == read(x_ptr, offsets) + read(y_ptr, offsets)
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = x + y
    tl.store(out_ptr + offsets, out, mask=mask)
```

多个内核的文件，在文件开头的 docstring 里写 `launch:`（启动顺序）、`alias:`、文件级 `disjoint:`；多 GPU 的文件还写 `ranks:`、`collective:`、`symmetric:`。逐行的含义见 [演示 2](docs/demos/02-spec-and-lock.md)。

### 验证器替内核做了什么

- **逐 lane 降级**：引入符号 `pid` 与符号 `lane`，把每个 tile 值取成“第 lane 个元素”，于是内核体变成一段标量 Boogie++ 程序。
- **四类旁条件**：
  - 写–写不重叠：不同（pid, lane）的写入地址互不相同；
  - 覆盖性：声明的输出区间被写到；
  - 读写独立：别的 lane 的写入不影响本 lane 的读取；
  - frame：掩码为假的地址没有被改写。
- **内存模型**：同一元素类型的指针共用一张内存图（int 用 `mem`，f32 用 `memf`），地址是绝对地址，所以指针之间是否重叠由地址决定。`disjoint:` 声明的指针对按区间不重叠处理，这是人给的前提；没声明的指针对按可能重叠处理，跨指针的读写独立与写写不重叠也生成旁条件，证不出来就拒收。原地操作可以写 `assumes: out_ptr == x_ptr`。
- **并发结构**先画成先后顺序图（`triton/concurrency.py`），旁条件只为图上无序的访问对生成。

逐 lane 过程和旁条件都由同一个 wp / VC / Z3 内核验证。选 Triton 而不是 CUDA 或 PTX 的理由：内核是 Python，解析零成本；语义上 tile 是定长向量，逐 lane 符号化后就是标量程序。代价是验证的是模型而不是编译后的 PTX，Triton 编译器仍是独立信任边界。

### 多内核与启动顺序

一个文件里可以有多个内核。文件开头的 docstring 用 `launch:` 声明启动顺序：分号分隔阶段，阶段之间顺序执行，同一阶段里的内核并发执行。

- 并发阶段里的内核，一方写的缓冲区不能是另一方读或写的缓冲区，除非在文件级 `disjoint:` 里声明它们不重叠；否则直接拒收并列出所有冲突的缓冲区。
- 顺序启动的内核之间没有竞争。

### barrier

`tl.debug_barrier()` 把内核切成几段。它是 block 级的同步（PTX 的 `bar.sync`）：只保证同一个程序（block）里的 lane 都到齐，不同程序之间没有先后。

- 每段各用一张内存图，同一段内的访存都要比。隔着 barrier 的两个访存，只有不同程序的 lane 之间要证地址不同；同一个程序里，读别的 lane 在 barrier 之前写的地址是允许的。
- 跨程序的数据传递要拆成多个内核，用 `launch:` 声明先后。
- docstring 里每个 barrier 写一行 `barrier:`，说明这一段结束时内存满足什么，写法与 `ensures` 相同。
- 验证器先把它当作逐 lane 的结论证一遍，再结合这一段的写写不重叠与块内覆盖性，抬升成“本程序写过的每个地址都成立”的形式交给下一段。
- 抬升的条件：不变式里 `read(p, e)` 的 `p` 在这一段被写入时，`e` 必须是本 lane 在这一段写 `p` 的偏移；不变式里不能引用读进来的值，可以引用所在循环的循环变量。
- barrier 可以出现在内核体顶层、与 lane 无关的 `if` 分支里、循环次数与 lane 无关的循环里：同一个程序的所有 lane 走过的 barrier 序列相同。

例子：`two_phase.py`（正确）与 `two_phase_bug.py`（少了 barrier）、`branch_barrier.py`（barrier 在与 lane 无关的分支里）、`loop_barrier.py`（循环体里每轮一次 barrier）。见 [演示 3](docs/demos/03-concurrency.md)。

### 原子操作

- `tl.atomic_add` 的内存安全照常验证：越界，以及它与非原子读写之间没有冲突。
- 同种可交换的原子操作之间允许命中同一个地址（加、max、min）；不同种的原子操作之间、以及不可交换的原子操作（`tl.atomic_xchg`、`tl.atomic_cas`）之间要证地址不同。
- 原子操作返回的旧值取决于各 lane 的原子操作以什么顺序串行化：验证时按无约束变量处理，不能出现在 `ensures` 里，循环不变式必须对所有可能的旧值成立。
- `tl.atomic_max` / `tl.atomic_min` / `tl.atomic_xchg` / `tl.atomic_cas`（int 指针）只验证内存安全，没有功能规约。
- 功能规约写成 `ensures: all(read(p, i) == old_read(p, i) + atomic_sum(p, i) for i in range(n))`：每个地址的最终值等于旧值加上内核里所有命中它的原子加的贡献之和。验证按顺序化进行，int 加法可交换，所以结论与真实执行顺序无关。贡献的地址和值取自内核的原子加语句，规约不对它们另提要求。
- 目前只支持只用原子加写入、没有循环、一维 grid、恰好一个被写的 int 指针的内核。完整例子：`examples/triton/atomic_scatter_add.py`。

### 二维 tile

用 `tl.arange(0, BLOCK)[:, None]` / `[None, :]` 标出轴，tile 值取成“第（lane0, lane1）个元素”，形状按 NumPy 规则广播。规约多两行：`covers:` 声明输出地址空间，`tiles:` 说明每个坐标由哪条轴的 tile 铺满。

```python
@triton.jit
def transpose_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     STRIDE: tl.constexpr):
    """triton-fv
    const: BLOCK_M = 16
    const: BLOCK_N = 16
    const: STRIDE = 32
    size: x_ptr = 1024
    size: out_ptr = 1024
    disjoint: x_ptr out_ptr
    assumes: M >= 0 and N >= 0
    assumes: M <= n_programs0 * 16 and N <= n_programs1 * 16
    assumes: M <= 32 and N <= 32
    tiles: m = offs_m, n = offs_n
    covers: out_ptr = n * 32 + m where 0 <= m and m < M and 0 <= n and n < N
    ensures: not mask or read(out_ptr, offs_n * 32 + offs_m) == read(x_ptr, offs_m * 32 + offs_n)
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    mask = (offs_m < M) and (offs_n < N)
    x = tl.load(x_ptr + offs_m * STRIDE + offs_n, mask=mask)
    tl.store(out_ptr + offs_n * STRIDE + offs_m, x, mask=mask)
```

二维内核的步长要用 `const:` 固定：符号步长下地址是非线性约束，SMT 求解器判不了。

### 分支与循环

- **分支**：内核体可以有 `if` 分支，旁条件按分支组合逐条路径生成。
- **gather**：地址可以依赖读进来的数据（`tl.load(x_ptr + idx)`）。这时下标是否越界取决于输入数据，写在 `requires` 里。同一地址被多个 lane 命中（scatter）的内核会被旁条件拒收。
- **循环**：内核体可以有 `for k in range(...)` 循环，循环不变式写在 docstring 的 `invariant:` 行里（多个循环时写成 `invariant <循环变量>: …`）。
  - 规约里可以用 `all(条件 for j in range(a, b))` / `any(...)` 写有界量词。
  - 循环之前定义且循环里不改写的变量、以及循环体不改写的前条件，会自动补进不变式。
  - 循环体里可以有 `tl.store`，但写入地址和掩码不能依赖循环变量或循环里赋值的变量；循环体里地址随迭代变化的读取不进旁条件，这样的指针不能再被写入。
  - 循环里写内存时，不变式要说明循环结束时的内存状态（包括被掩码屏蔽的地址没有变）。

例子：`examples/triton/maxpool1d.py` 和 `examples/triton/loop_store.py`。

### 归约

- `tl.max(x, axis=d)` / `tl.min(x, axis=d)`：输入必须直接来自不带掩码的 `tl.load`，前端把它展开成带量词不变式的循环（结果不小于 / 不大于每个元素，且等于某个元素或仍是初始值），结果形状与 Triton 一致。归约结果与被归约的 lane 无关：按行归约后写回一行的地址时，这一行上的各 lane 写的是同一个地址、同一个值，验证器按良性冗余写入处理。例子：`examples/triton/tile_max.py`。
- `tl.sum(x, axis=d)` 与规约里的 `sum(p, a, b)`：`sum(p, a, b)` 表示 `p[a] + … + p[b-1]`（按 lane 从小到大依次相加），`tl.sum` 展开成循环，不变式直接引用未解释函数 `__sumi`。f32 指针也可以：加法按未解释函数建模（只固定求和顺序，不推理舍入），结果要用 `samebits` 比较。例子：`examples/triton/row_sum.py` 和 `blocksum.py`。

### 浮点

指针的元素类型默认是 int；`dtype: <指针> = f32` 声明为 IEEE 754 单精度浮点（`dtype: <标量参数> = f32` 声明浮点标量）。

- 支持的运算：`+ - * /`（就近舍入，可以溢出成无穷或产生 NaN）、比较、`tl.where`、`tl.maximum` / `tl.minimum`（按 maxNum / minNum）、`tl.full`、`tl.atomic_add`。整数字面量可以直接出现在 f32 表达式里（`x * 2`），int 变量不行。浮点 tile 的 `tl.max` / `tl.min` 暂不支持。
- 规约里 `read(p, off)` 读到的就是 f32 值，可以用 `isfinite(...)`、`isnan(...)`、`samebits(a, b)`；被掩码屏蔽的地址“没被改过”按逐位相同判断。
- `overflow: f32`（或 `--overflow f32`）为每个浮点运算的结果插入有限性断言。

例子：`examples/triton/clamp.py`、`add_f32.py`、`relu_f32.py`。

### 溢出检查

docstring 里写 `overflow: int32`（或命令行加 `--overflow`）时打开溢出检查：逐 lane 过程为每个算术运算的结果插入范围断言，结果落在 int32 范围内，机器上的回绕值才与这里的数学整数一致。输入数据或启动网格数没有上界时会报溢出，并定位到具体的语句行。

### 标志、死锁与锁

- **自旋等待与死锁检查**：`while tl.load(标志 + 偏移) == 常量: pass`（或 `!=`）是自旋等待，`tl.store(标志 + 偏移, 整数常量)` 是置位。被等待读过的指针是标志指针，只能用于这两种访问。死锁检查为每个等待的 lane 证明：有一个排名更小（程序号 × 块长 + lane 下标）的 lane 先把它等的地址置成能退出等待的值，或者入口时标志已经能退出等待；按排名归纳，所以不存在死锁。例：`flag_chain.py`（通过）、`flag_chain_cycle.py`（互相等待，死锁）、`flag_nobody.py`（等一个没人置位的标志）。
- **通过标志传数据**：写 `release:` 行（每处置位一行），说明置位之前本 lane 写的内容满足什么；等待之后这些内容对等待方可见。没有 `release:` 行时等待可能在入口时就退出，等待之后读别的 lane 写过的地址按无序处理，要证地址不同。这时置位必须是 `tl.atomic_xchg(标志, 值, sem="release")`，等待必须是带 `sem="acquire"` 的原子读，并且入口时标志还没被置位（用 `requires:` 给）。例：`flag_publish.py`。
- **跨内核的标志**：文件开头的 docstring 写 `launch: a; b` 和 `alias: b.flag_ptr a.flag_ptr`（两个指针参数是同一块缓冲区），后一个内核的等待可以由前一个内核的置位满足。例：`flag_two_kernels.py`。
- **互斥锁**：`locks: <指针>` 声明一把锁（人保证互斥）。验证器检查用法：获取和释放成对出现在同一块里、临界区里不再等待、锁指针只用于获取和释放；临界区里的访存之间有序，不要求地址互不相同。
- **锁不变式**：`lock_invariant: <表达式>`。入口时它成立（与 `locks:` 的互斥一样由人保证）；每次获取锁时受保护的数据换成任意满足它的状态，释放锁之前断言它。不变式里 `read` 的指针只能在临界区里访问，也不能出现在 `ensures` 里。只认对单个临界区成立的不变式，计数器的上界这类要靠逐 lane 的辅助变量。

### 多 GPU

- **集合通信算子当契约**：文件开头的 docstring 写 `ranks: <上界>`、`collective: <名字> <种类>(<参数>, …)`，`launch:` 的阶段里放算子的名字。算子之后，缓冲区在每个 rank 上等于各 rank 算子前的值按契约归约，下一个内核在入口假设它；算子之前那个内核的 `ensures` 对每个 rank 都成立，经算子带给之后的内核。`n_ranks` 是符号量，验证覆盖 1 到上界之间的任何 rank 数。支持 `all_reduce`、`broadcast`、`all_gather`、`reduce_scatter`，缓冲区限 int。算子的实现（NCCL）不在验证范围内。算子可以与内核在同一个阶段（不同的流上并发）；并发的内核不能访问算子写入的缓冲区，只读算子只读的缓冲区可以。
- **P2P（对称内存）**：文件开头的 docstring 写 `ranks: <rank 数>` 和 `symmetric: <指针> …`，内核里用 `triton_dist.rank()` / `num_ranks()` / `symm_at(指针, rank)`。这样的内核按 rank 各翻译一份：本 rank 的内存是 `mem`，别的 rank 的内存是 `__peer{j}`。跨 rank 的先后只来自标志上的 release/acquire：置位写成 `tl.atomic_xchg(triton_dist.symm_at(flag_ptr, j) + 下标, 值, sem="release", scope="sys")`，等待写成 `while tl.atomic_add(flag_ptr + 下标, 0, sem="acquire", scope="sys") == 值: pass`。验证器查三件事：
  - 等待 → 置位 → 置位之前的等待不成环（先等后置位会被拒收）；
  - `release:` 行说的是置位之前本 rank 写的数据满足什么，等待之后对等待方成立，入口时等待的标志必须还没被置位（用 `requires:` 给）；
  - 没有隔着标志的跨 rank 读写（一方的 put / get、另一方的本地读写）要证地址不同。
  - 没有 `release:` 行时等待可能在入口时就退出，不查死锁，等待之后的跨 rank 读写按无序处理。`ranks:` 在这里是确切的 rank 数；P2P 内核与集合通信算子不能写在同一个文件里。例：`p2p_ring.py`。
- **融合算子**：一个内核里的多轮环形 all-reduce（头 n-1 轮 reduce-scatter，后 n-1 轮 all-gather）。每一轮的 `release:` 行说明这一轮发出去的块满足什么，可以引用别的 rank 入口时的内存（`old_read(triton_dist.symm_at(in_ptr, j), off)`）。跨 rank 的先后有传递性：置位之前的访存先于等待之后的访存，中间隔着别的 rank 的置位与等待也算。后条件是 all-reduce 的契约：每个 rank 的输出等于所有 rank 的输入之和。例：`p2p_ring_allreduce.py`（3 个 rank、4 轮）。

命令、输出和真机结果见 [演示 4](docs/demos/04-multi-gpu.md)。

### 其它内建

- `tl.abs`（int 取相反数；f32 按符号位取反）、`tl.zeros` / `tl.zeros_like`、`tl.trans`（二维 tile 转置，参数要直接来自不带掩码的 `tl.load`）。
- `tl.dot`（两个二维 tile 的矩阵乘；没写 `allow_tf32=False` 时备注会提醒它默认按 TF32 计算）、`tl.cumsum` / `tl.sort` / `tl.flip`（整块 tile 上的操作）、`tl.exp` / `tl.log` / `tl.sqrt` / `tl.rsqrt` / `tl.sigmoid` / `tl.tanh` / `tl.erf` / `tl.sin` / `tl.cos` / `tl.floor` / `tl.ceil`。
- `tl.dot`、`tl.cumsum` / `tl.sort` / `tl.flip` 与数学函数的结果按未解释函数建模：验证的是访存越界、竞争与覆盖性，不断言数值，也不检查结果是否有限（备注里会写明）。
- 补维下标 `[:, None]` / `[None, :]` 也可以用在 `(k + tl.arange(0, BK))` 这样的一维表达式上；`range` 的步长可以是 `tl.constexpr` 参数。
- 同一个指针可以写多次（如 RoPE 的两半）：各次写入之间要证地址互不相同，覆盖性按各次写入的并集算。`tl.reshape` / `tl.view` 只支持形状不变的情况。

### 失败定位

失败反馈里的行号是内核源码行号：

- 越界会定位到具体是哪一次访存（“访存越界：x_ptr 的下标不在 size 声明的范围内”）；
- 后条件不成立定位到 `tl.store`；
- 旁条件定位到对应的 `tl.store` / `tl.load`。

反例里的数组是结构化的值（`{else 0, [3] = 5}`）。

标志、锁与多 GPU 这几节里的特性暂只支持一维 grid，自旋等待不能与 `tl.debug_barrier` 同用；同一个文件里各内核的启动规模按同一组 `n_programs` 建模。

## 普通 Python 子集前端

`--python` 验证普通的 Python 函数（`uv run boogiefv --python examples/python/sum_to.py`）。输入是带类型标注的顶层 `def`（最后一个是入口），规约写在 docstring 里：

```python
def sum_to(n: int) -> int:
    """requires: n >= 0
    ensures: 2 * result == n * (n - 1)
    invariant: 0 <= i and i <= n
    invariant: 2 * s == i * (i - 1)
    """
    s = 0
    i = 0
    while i < n:
        s = s + i
        i = i + 1
    return s
```

支持的子集：

- **类型**：`int`、`bool`、`list[int]`（参数和返回值要有标注，`-> None` 表示没有返回值）。
- **语句**：赋值（含 `a = b = e` 与 `a, b = b, a`：先求值右边，再从左到右赋值）、增量赋值、`if` / `elif` / `else`、`while`、`for k in range(...)`（步长是正整数常量）、`return`（只能在函数末尾，或各分支都以 `return` 结尾的 `if` / `else`）、`assert`、`pass`、`a.append(v)`、调用没有返回值的函数。
- **表达式**：整数与布尔字面量、`+ - * // %`（除数是正整数常量）、一元负号、比较、`and` / `or` / `not`、`len(a)`、`a[i]`、`min(a, b)` / `max(a, b)` / `abs(x)`（规约和循环条件里只能用于不读内存、不调用函数的表达式）、函数调用。
- **规约**：`requires:` / `ensures:`（`result` 是返回值，`old(e)` 是入口时的值）、`invariant:`（多个循环时写成 `invariant <循环变量>: …`）、`decreases:`、`overflow: int32`；规约里可以用 `all(...)` / `any(...)` 有界量词和 `sum(a, lo, hi)`。

`list[int]` 的模型是一张整数 map 加一个长度变量 `a__len`：按下标读写，`append` 就是在 `a__len` 处写入再把长度加一，列表参数自动带上 `a__len >= 0`。列表按值传递，没有别名（`b = a`、函数返回列表都不支持）。下标读写带越界断言，失败时定位到那一行；`assert` 不成立和溢出也定位到具体的语句行。被调用的函数要写 `ensures:`，调用按契约验证。

`while` 循环可以在 docstring 里写 `decreases: <整数表达式>`：验证器额外证明它在每轮开始时非负、循环体执行后严格变小，于是循环一定终止。`for k in range(lo, hi, step)` 不用写。终止度量和循环不变式一样是证明提示，不进规约 hash。

不支持的（直接拒绝）：浮点、异常、类、闭包、递归、生成器、推导式、`break` / `continue`、中途 `return`、切片、模块级变量。`examples/python/` 下 12 个函数文件里 10 个验证通过，2 个故意写错的被拒收。

## Boogie++ 语言

继承的 Boogie 核心设施：

- 多个 `procedure`（最后一个是入口）、`requires`、`ensures`、`modifies`、过程调用 `call r := f(a)`、全局变量、ensures 里的 `old(e)`；递归过程要写 `decreases e`（过程级终止度量）。
- 赋值（int 与 bool）、if、while、`invariant`、可选的 `decreases e`（终止度量：证明 e 每轮非负且严格下降）。
- `div` / `mod`（除数必须是正整数常量）。
- `bv8` / `bv16` / `bv32` / `bv64`：补码整数，算术回绕、比较按有符号数。
- `f32`：IEEE 754 单精度浮点，`+ - * /` 就近舍入，比较按 IEEE 语义（`< <= > >= ==` 遇 NaN 为假，`!=` 为真）；`isnan(e)` / `isinf(e)` / `isfinite(e)`、`samebits(a, b)`（逐位相同）；int 与 f32 不能混用。
- `assert`、`assume`、`havoc`、`barrier`（同步点：验证时不起作用，具体执行时让出）。
- `function` / `axiom`：未解释函数与公理，公理是每条 VC 的前提；函数要声明在使用它的过程之前，公理里的自由变量要显式用 forall 绑定；函数也可以带函数体（按宏展开，函数体只能引用参数、不能递归），返回类型可以是 `bool`。
- `ite(c, a, b)`：算术表达式里的条件选择。
- map、数组读写和 `forall` / `exists` 量词。

Boogie++ 面向通用代码验证，领域扩展是可选的前端层。

## 评估

### 单元测试与示例

现有 **548 个单元测试全部通过**，dsh 插件另有 23 项测试。`examples/triton/` 下 39 个内核文件里 31 个验证通过，另外 8 个是故意写错的（运算符写错、无掩码越界、二维列区间重叠、scatter 丢更新、并发内核读写同一缓冲区、缺 barrier、互相等待的标志、没人置位的标志），被正确拒收；`examples/python/` 下 12 个函数文件里 10 个验证通过，2 个故意写错的被拒收；`examples/boogie/` 下 16 个 Boogie++ 程序：14 个通过，2 个故意写错的被拒收。每次 push 或 pull request 会由 GitHub Actions 自动安装环境并运行测试。

### TensorLean bug 模式的交叉核验

TensorLean（arXiv:2612.05654）在 FlashAttention-2/3/4、DeepGEMM、Liger Kernel 的生产内核里报了 66 个此前未知的 bug，分八类。BoogieFV 能查其中五类；不终止这一类，循环写了 `decreases` 也能查（死锁没有建模）。`examples/tensorlean/` 给前五类各写了一个最小的 Triton 复现内核和一个修好的版本：

| TensorLean 的类别 | 最小复现 | BoogieFV 的结论 | 修好后 |
|---|---|---|---|
| 数据竞争：尾块写进下一组（DeepGEMM） | `grouped_tiles.py` | FAIL，不重叠旁条件 | PASS |
| 数据竞争：缓存槽位写溢出（FlashAttention-3） | `kv_cache_spill.py` | FAIL，不重叠旁条件 | PASS |
| 内存访问错误：布局算错 | `layout_oob.py` | FAIL，访存越界或后条件不成立 | PASS |
| 未初始化 / 输出没写到 | `unwritten_tail.py` | FAIL，覆盖性旁条件 | PASS |
| 数值：-inf 减 -inf 得 NaN（Liger Kernel） | `softmax_rescale.py` | FAIL，浮点结果不是有限值 | PASS |
| 不终止 / 死锁 | `bugs/cases/infinite_loop/` | FAIL，循环度量不下降 | PASS |

这些是最小复现，不是那些生产内核本身：它们用 CUDA C++ / CuTe DSL、TMA、warp 特化、`tl.dot`、exp 等，超出本项目的 Triton 子集。

### bug 分类体系与触发数据重放

`bugs/` 是一套自顶向下的缺陷分类（`bugs/taxonomy.json`）：症状 → 细分 → 最细的 bug 类型（叶子），叶子下面挂具体样例。节点可以有多个父节点，同一个 bug 类型可以从不同角度归类（比如“原地 stencil”既是读-写冲突，也是缓冲区重叠）。每个样例（`bugs/cases/<id>/`）包含带 bug 的代码、修好的代码、会出错的数据（`case.json` 里的 `trigger`）和预期结论。

对每个样例问两个问题：

- **静态**：验证器对带 bug 的代码怎么判？
- **重放**：在会出错的数据上真正执行一遍，会发生什么？并发内核的顺序是固定下来的：逐 lane 过程是协程，调度器（`boogiefv/schedule.py`）按 `sequential`（逐个执行到底）、`reverse`（逆序）、`interleaved`（所有 lane 轮流各走一步，每步是一次读或写内存；`tl.atomic_add` 的读-改-写算一步）三种调度各跑一遍，也可以在 `trigger` 里用 `order` 指定哪几个 lane、按什么顺序执行。同一份数据换一种调度，最终内存不同就是数据竞争。
- **穷举交错**：三种调度是手挑的；`--explore` 用动态偏序约简（DPOR）穷举参与竞争的 lane 之间的所有相关交错，列出有几种最终状态。`ww_scatter` 穷举出 3 种（1、2、3），换成原子加的版本只有 1 种；`atomic_return` 穷举出 6 种；`missing_barrier` 穷举出 2 种，补上 barrier 后只有 1 种。

```bash
uv run python tools/bug_taxonomy.py                # 分类树 + 每个样例的结论
uv run python tools/bug_taxonomy.py --no-replay    # 只跑验证器
uv run python tools/bug_taxonomy.py --only race    # 只看某一类
uv run python tools/bug_taxonomy.py --show ww_scatter   # 打印一个样例的代码和触发数据
uv run python tools/bug_taxonomy.py --explore      # 穷举交错，列出每个样例有几种最终状态
```

当前 43 个分类节点、27 个叶子、22 个样例：带 bug 的代码 19 个被验证器拒收，1 个被前端拒绝（并发内核读写同一缓冲区），2 个漏检。漏检的两类都登记在案，重放时 bug 确实发生：

| 漏检的样例 | 为什么查不出 | 重放时 |
|---|---|---|
| 原子操作的返回值依赖调度（`atomic_return`） | `tl.atomic_add` 只验证内存安全，返回值不在验证范围内 | 正序输出 [0, 1, 3]，逆序 [5, 3, 0] |
| 规约太弱（`weak_spec`） | 规约只说了下界，实现把上界写错了 | 输出与修好的版本不同；同一份实现补全规约后（`strict.py`）验证器就能拒收 |

**可视化前端**：`bugs/viewer/` 是一个不依赖任何框架的静态页面，代码里不写死任何数据：分类树、样例、代码、触发数据都在运行时读上面那些 JSON（和 Python 侧读的是同一份文件），结论的显示文字和验证结果来自本地服务。

```bash
uv run python tools/bug_taxonomy_viewer.py     # http://127.0.0.1:8765/bugs/viewer/
```

- **分类树**：自顶向下展开，叶子右边是它的样例；可拖动、缩放、搜索，点大类标签只放大那一棵子树。
- **检出矩阵**：每个样例一行的表（所属分类、验证器结论、重放结论、是否符合预期）。
- **样例详情**：三份代码（带 bug / 修好 / 只补全规约）与逐行差异、触发数据、“不同调度下的最终状态”——只列随调度而变或与修好的版本不同的地址。
- 打开页面后逐个样例跑验证器与重放，结果陆续显示；`?case=<id>`、`?node=<id>`、`?view=matrix` 可以直接链接到某个样例、分类或矩阵。
- 服务只监听 127.0.0.1。前端脚本的纯逻辑（建模、布局、差异、状态对比）用 `node --test bugs/viewer/model.test.mjs` 测。

### GPU 对照测试

`tools/gpu_diff.py` 在真实 GPU 上运行 `examples/triton/` 里的内核，与纯 Python 参考实现比对，用来确认“验证结论与实际执行一致”。显存用 ctypes 调 libcudart 申请，不依赖 torch；脚本只在带 GPU 的环境里运行，验证器本身不依赖它。

Triton 3.0 首次运行时会用 setuptools 编译一个小扩展，而 setuptools 会读当前目录的 `pyproject.toml`，所以先 `cd` 到别处：

```bash
cd /tmp && CUDA_VISIBLE_DEVICES=0 python /path/to/BoogieFV/tools/gpu_diff.py
```

最近一次结果（triton 3.9.0，一维 n ∈ {0, 1, 127, 128, 129, 1000}，tile_max / row_sum 用 M ∈ {16, 32}，blocksum 用 n ∈ {0, 128, 256, 1024}，二维 9 种 M×N，共 137 组）见 `docs/gpu-diff-output.txt`：19 个验证通过的内核全部一致；`vector_add_bug` 在 n ≥ 1 时与参考不符；`oob` 在 n 不是 128 的整数倍时改写了边界外的哨兵元素；`add2d_bug` 漏写的元素个数与预期逐项吻合；`scatter_add` 在两个 lane 命中同一个下标时丢更新；`atomic_scatter_add` 用原子加，不丢更新。

### 变异测试

`tools/mutate.py` 给验证通过的内核注入实现错误（规约不动），看验证器能否拒收。最近一次结果（16 个内核，340 个变异体）见 `docs/mutation-output.txt`：264 个被验证器给出反例拒收，68 个被前端拒绝，8 个漏过。漏过的八个是等价变异体，在 GPU 上与参考实现比对 0 处不符。`atomic_scatter_add` 的功能规约里每个 lane 的贡献取自内核的原子加语句，规约不独立于实现，改掉下标算法不会被告警，所以不在这项统计里。

```bash
uv run python tools/mutate.py            # 只跑验证器
uv run python tools/mutate.py --gpu      # 漏过的变异体再上 GPU 比对
```

### 闭环评估

用 KernelBench Level 1 的原题做对照：纯 dsh 与接入交付闸门两组，模型自己写内核，闸门组还要写规约并通过验证；正确性和加速比用 KernelBench 官方判分。方法、结果和发现见 [演示 6](docs/demos/06-kernelbench-eval.md) 与 REPORT 第 6.8 节。

## 规约锁定与 agent 权限

- **锁定内容**：对外前后条件、函数契约、人工确认的假设和公理；锁定后记录版本或 hash。
- **agent 可修改**：实现代码、内部循环不变式等证明提示。
- **agent 不可修改**：已锁定的规约，也不得通过新增 `assume` 绕过证明。
- **规约可能有误时**：agent 停止修改并请求人工复核。
- **最终交付**：实现、锁定规约和与之绑定的验证报告。

循环不变式和终止度量允许调整，因为它们不改变对外正确性要求，且仍须通过全部验证条件。

规约锁定的实现：规约 hash 只覆盖对外规约（Boogie++ 的全局变量、未解释函数与公理、每个过程的签名、`requires` / `ensures` 和过程体里的 `assume`；Triton 与 Python 的 docstring 规约行（不含 `invariant:` / `decreases:`）加参数签名），实现、内部循环不变式和终止度量不参与，改排版也不算改规约。人工确认后用 `lock` 子命令把 hash 写进 `<文件>.lock.json`，之后每次验证都先核对；不一致就直接拒收（退出码 3），不做验证。

```bash
uv run boogiefv lock --triton examples/triton/vector_add.py
uv run boogiefv --triton examples/triton/vector_add.py
```

agent 修复闭环由 `boogiefv.agent_loop` 实现：先 lock，再循环“验证 → 把失败项整理成 JSON 反馈 → agent 交补丁 → 比对规约 hash → 再验证”。改动规约的补丁直接退回，源文件不动；只有全部通过才写回。agent 可插拔：`manual`（默认，人改文件后回车）、`scripted`（预设补丁，测试和演示用）。三个演示见 [docs/agent-loop-demo.md](docs/agent-loop-demo.md)。

```bash
uv run boogiefv lock --triton examples/triton/vector_add_bug.py      # 闭环要求目标文件已有 lock
uv run python -m boogiefv.agent_loop --triton examples/triton/vector_add_bug.py
```

DeepSeek Harness 的插件在 `tools/dsh/`：把验证器接进 dsh 的 agent loop，并强制交付闸门。

- 规约没经人确认锁定就不验证；验证不通过不能交付；始终过不去就停下来等人，停下来和交付是两个独立状态。
- 模型只能调 `boogiefv_verify` / `boogiefv_deliver` / `boogiefv_stop` / `boogiefv_status`；锁定和解锁是只有人能敲的命令 `/boogiefv-lock` 和 `/boogiefv-unlock`；钩子拒绝模型自己锁定、解锁或改状态文件。
- 锁定前先查规约空洞，有空洞就拒绝锁定（`--force` 才锁），警告显示在锁定命令、状态和面板里。
- 锁文件和状态文件模型用 bash 就能改写，所以插件在内存里另存权威状态，文件带本进程密钥的签名：模型改写、伪造或删掉它们都不影响闸门结论，进程重启后旧锁要人重新确认。
- dsh 右侧栏的“BoogieFV 闸门”面板列出每个文件的状态、当前规约和说明。

用法见 [tools/dsh/README.md](tools/dsh/README.md)，一次真实的交付过程见 [演示 5](docs/demos/05-dsh-gate.md)。

`--json` 时标准输出只有一个 JSON 对象，方便脚本或 agent 调用：验证结果是 `{"status": "PASS" | "FAIL" | "UNKNOWN", "spec_version", "source_version", "spec_locked", "spec_matches_lock", "unreachable", "results": [...], "warnings": [...], "notes": [...]}`（`unreachable` 是失败的反例不满足过程前条件的条数，`warnings` 是规约空洞），`lock` 是 `{"status": "LOCKED", "spec_version", "lock_file"}`，出错是 `{"status": "ERROR", "kind": "usage" | "io" | "parse" | "spec_lock" | "internal", "error"}`。退出码：0 通过，1 有反例，2 unknown 或输入错误，3 规约锁定被破坏。`lock` 子命令出现在参数里任意位置都算。

## 验证语义与边界

- 默认验证**部分正确性**：若程序终止，则满足后条件。循环写了 `decreases e` 就同时证明终止（每轮开始时 e ≥ 0，循环体执行后 e 严格变小）；递归过程必须写 `decreases e`（只引用它的参数），每个递归调用处要求被调用过程的度量（按实参）严格小于本过程的度量，直接或间接递归都算；不写 `decreases` 的循环仍只按部分正确性处理。
- 初始整数采用数学整数；Boogie++ 另有 `bv8` / `bv16` / `bv32` / `bv64` 类型按补码回绕，Triton 前端用 `overflow: int32` 做范围检查。
- Triton 的 `//` 和 `%` 按 C 的语义：商向零截断，余数与被除数同号（被除数为负时与 Python 的 `//` 和 `%` 不同）；两边都是编译期常量时按 Python。Boogie++ 核心的 `div` / `mod` 是欧几里得语义，Python 前端的 `//` 和 `%` 是 Python 语义。
- 失败的反例不满足过程的前条件时，报告里点明这是从入口到不了的状态，应加强循环不变式或前条件，而不是改规约。
- 规约空洞检查：前条件或循环不变式不可满足时，VC 的前提恒假，任何后条件都能“证过”。验证器查一遍这些式子的可满足性，不可满足的地方报“规约空洞”（前条件自相矛盾、不变式自相矛盾、循环不可达、循环体不可达、循环不会退出），不影响 PASS / FAIL。
- f32 按 IEEE 754 单精度精确建模：舍入、溢出成无穷、NaN 的比较语义、运算顺序都在模型里；数值误差上界暂缓。
- 通用并发、网络通信不在第一版范围内。
- Triton 前端只覆盖上面列出的子集，不代表完整的 Triton；`disjoint:` 声明的指针区间不重叠是人给的前提，不是验证出来的。
- `tl.debug_barrier` 只同步同一个程序（block）里的 lane，跨程序的数据传递要拆成多个内核；分支或循环里的 barrier 要求分支条件、循环次数与 lane 无关，也不依赖读进来的值；带 barrier 的内核不支持 `atomic_sum` 功能规约。
- 循环的验证条件带上下文前提：嵌套在别的循环或 `if` 分支里的循环，除了自己的不变式与循环条件，还假设外层循环的不变式与条件、外层分支的条件成立（最外层的循环没有这类前提）。
- 普通 Python 前端同样只覆盖列出的子集：列表按值传递、没有别名；`for k in range(...)` 自动带终止度量，`while` 要自己写 `decreases:`。
- 验证结论针对 Boogie++ 的形式化模型；模型与真实硬件之间仍需要可信的语义提取。

## 当前状态

核心层是 **Boogie 核心语法**的一个子集（早期 IMP 原型已删除）：

- 多个 `procedure`（最后一个是入口）、`requires` / `ensures` / `modifies`、过程调用、全局变量、`old(e)`；
- 赋值（int 与 bool）、if、while + `invariant`（可选 `decreases`）、`assert` / `assume` / `havoc`、`div` / `mod`；
- map/数组读写、`forall` / `exists` 量词、`ite`；
- `bv8` / `bv16` / `bv32` / `bv64`、`f32`、未解释函数与公理（`function` / `axiom`）。

自研 wp 与 Z3 求解之上已加入：

- 变量声明、作用域与类型检查；替换避免变量捕获；
- JSON 验证报告、源码行号与规约 hash、规约锁定（`lock`）；
- 反例是否满足前条件的标注，失败时定位到源码行；
- Triton 子集前端（`--triton`）：逐 lane 降级 + 不重叠、覆盖、读写独立、frame 旁条件，支持一维与二维 tile；
- 普通 Python 子集前端（`--python`）：带类型标注的函数 + docstring 里的规约，列表按值传递；
- agent 修复闭环（`boogiefv.agent_loop`）：lock → 验证 → 结构化反馈 → agent 改实现 → 再验证；
- DeepSeek Harness 插件（`tools/dsh/`）：交付闸门与右侧栏的观测面板；
- 自旋等待与死锁检查（`triton/flags.py`、`triton/side_conditions.py`）：标志上的 `while tl.load(...) == 常量: pass` 与置位，每个等待的 lane 都有一个排名更小的 lane 先置位；
- 锁不变式（`lock_invariant:`）与通过标志传数据（`release:`）；
- 多 GPU：集合通信算子当契约、P2P（对称内存）、一个内核里的多轮环形 all-reduce；
- Boogie++ 具体解释器与调度器（`interp.py` / `schedule.py`）：在触发数据上按固定的并发顺序重放内核；
- bug 分类体系（`bugs/`）：43 个分类节点、27 个叶子、22 个样例，每个样例给出验证器的静态结论和重放结论；
- barrier 分段（`tl.debug_barrier`）：block 级同步，只排同一个程序里的 lane；各段各用一张内存图，同一段内和跨程序的访存都要比；`barrier:` 不变式从逐 lane 的结论抬升成本程序写过的每个地址都成立的内存事实；重放与穷举交错也按程序、按段推进；
- 并发层（`triton/concurrency.py`）：把内核的并发结构显式化成先后顺序图，旁条件只为图上无序的冲突访问对生成，各阶段的内存图和阶段间事实的抬升也在这一层；
- 有界模型检测（`explore.py`）：用 DPOR 穷举逐 lane 过程的交错，列出所有可能的最终内存；
- 可视化前端（`bugs/viewer/`）：从同一份 JSON 画出分类树、检出矩阵和样例详情，不含写死的数据。

完整 Boogie 兼容层尚未实现。后续按设计文档继续推进。

## 开发路线

1. **通用 Boogie 核心子集**：解析、类型检查、赋值/if/while、pre/post/inv、自研 wp + Z3。
2. **通用表达能力**：map/数组、量词、过程契约、结构化反例。
3. **可插拔领域扩展机制**：以 Triton 子集为首个案例，验证逐 lane 正确性、越界、覆盖、不重叠和读写独立。
4. **agent 闭环**：规约锁定、失败反馈、实现修复与不变式调整。
5. **评估**：通用程序与 kernel 的 benchmark、修复轮数、有无反例反馈对比、unknown 比例；KernelBench Level 1 的 dsh 对照实验已有第一批结果（见 REPORT 第 6.8 节）。
6. **可选扩展**：简单浮点案例、官方 Boogie 差分对照。
7. **并发与同步建模**（理论路线见 REPORT 第 9 节）：barrier 分段与不变式（第一版已支持）、rely-guarantee、权限与共享区域协议、有界模型检测、原子操作返回值、终止性（循环的 `decreases` 已支持）与死锁、多 GPU（集合通信、P2P、融合算子已支持）。

## 参考与相关工作

- **Boogie**：中间验证语言与 VC 生成架构；
- **Dafny**：真实语言经 Boogie 接入 SMT 的代表；
- **GPUVerify**：将 GPU kernel 的领域语义翻译到 Boogie/Z3 的代表；
- **TensorLean**：面向生产级 NVIDIA GPU kernel 的 PTX 级形式化验证框架，采用张量级规约、happens-before 并发模型、半环不变式推断和浮点容差证明；其“数学与内存布局解耦”的规约设计尤其值得本项目借鉴。2026-12-04 起开源了 PTX 语义、规约语言、证明重构层和已导出的证明（[仓库](https://github.com/TensorLean/TensorLean)，Apache-2.0），论文见 [arXiv 2612.05654](https://arxiv.org/abs/2612.05654)，[官方博客](https://tensorlean.ai)有完整流程说明；产生证明的验证引擎没有开源；
- **TileLang / Triton / Ascend C**：首个 kernel 领域扩展的抽象设计参考；
- **Lean**：交互式定理证明，与本项目的自动 SMT 验证形成互补。
