"""Triton 子集前端：把 @triton.jit 内核翻译成 Boogie++ 的逐 lane 过程与旁条件。

思路：一个 Triton 内核对所有 lane 的行为是"同一个标量程序作用在不同的 lane 下标上"。
所以前端引入符号化的程序号（__pid0/__pid1）和 lane 下标（__lane0/__lane1），把 tile 值
都取成"第 (lane0, lane1) 个元素"，内核体就变成一段标量代码，可以直接交给 Boogie++ 的
wp/VC/Z3 验证。"所有 lane 合起来也对"由自动生成的旁条件保证：
  - 不同 (pid, lane) 的写入地址互不相同（否则互相覆盖，逐 lane 结论不成立）；
  - 输出地址空间里的每个地址都被某个 (pid, lane) 写到（覆盖性）；
  - 其他 lane 的写入地址不等于本 lane 的读取地址（读写独立）。

所有指针共用一张内存图（mem），地址是绝对地址，所以指针之间是否重叠由地址决定，
不再假设"不同指针指向互不重叠的内存"。disjoint: 声明的指针对按区间不重叠处理
（这是人给的前提）；没声明的指针对按可能重叠处理，跨指针的读写独立与写写不重叠
也生成旁条件，证不出来就拒收。

支持的子集：
- 参数：指针（默认按 _ptr 后缀识别，或用 pointers: 列出）、int 标量、
  tl.constexpr 常量（必须用 const: 给出具体值，覆盖性证明需要）。
- 语句：赋值、if/else、tl.load、tl.store、tl.atomic_add、tl.atomic_max、tl.atomic_min、tl.atomic_xchg、
  tl.atomic_cas、tl.where、pass、
  for k in range(...)（必须给出 invariant: 提示；循环体里可以 tl.store，但地址和掩码不能
  依赖循环变量或循环里赋值的变量；循环体里地址随迭代变化的读取所在的指针不能再被写入）、
  tl.debug_barrier()（把内核切成段，可以出现在内核体顶层、与 lane 无关的 if 分支里、循环
  次数与 lane 无关的循环里；每段各用一张内存图，旁条件只比同一段内的访存，barrier: 行
  给出这一段结束时的内存事实并抬升成本程序写过的每个地址都成立的形式）。
- 表达式：+ - *、// 和 %（除数必须是正整数常量；按 Triton 的语义向零截断、余数与被除数同号，
  两边都是编译期常量时按 Python）、一元负号、比较、and/or/not、
  tl.program_id(axis=0/1)、tl.arange(0, BLOCK) 及其 [:, None] / [None, :] 下标
  （二维内核里裸的 tl.arange 只能单独用于一维的地址、掩码或值）、
  tl.full、tl.maximum / tl.minimum、tl.cumsum / tl.sort / tl.flip（整块 tile 上的操作，结果按未解释
  函数建模）、tl.max / tl.min / tl.sum（沿一条轴归约，参数必须直接是
  不带掩码的 tl.load 的结果）；规约里可以用 all(条件 for j in range(a, b)) 和
  any(...) 写有界量词，用 sum(p, a, b) 表示 p[a] + … + p[b-1]。
- 指针的元素类型默认是 int；dtype: <指针> = f32 声明为 IEEE 754 单精度浮点。f32 值支持
  + - * /（就近舍入）、比较、tl.where、tl.maximum / tl.minimum（按 maxNum / minNum）、
  tl.full、tl.atomic_add；浮点 tile 的 tl.max / tl.min 暂不支持。整数字面量可以直接出现在
  f32 表达式里（x * 2），int 变量不行。
- tl.atomic_add / tl.atomic_max / tl.atomic_min / tl.atomic_xchg / tl.atomic_cas：内存安全（越界，与非原子
  读写、不同种的原子操作之间没有冲突）照常验证；同种可交换的原子操作（加、max、min）之间允许命中
  同一个地址，交换、比较交换与任何原子操作都算冲突。原子写入的指针的最终内容取决于
  调度顺序，不能出现在规约里；原子操作返回的旧值按无约束变量处理（规约和循环不变式必须对所有
  可能的旧值成立）。
- 规约写在 docstring 里：requires / ensures / assumes / size / const / pointers /
  covers / tiles / overflow / invariant / disjoint / dtype / barrier，其中 read(p, off) / old_read(p, off) 表示读 p+off 处的元素。
  requires 可以引用内核变量（mask、offsets 等），但只能是第一次 tl.load 之前定义的。
- 同一个指针参数可以写多次（各次写入的地址要互不重叠，覆盖性按各次写入的并集算）；
  旁条件按分支组合逐条路径生成。
- 二维内核的步长必须用 const: 固定：符号步长下地址是不重叠与覆盖性变成非线性约束，
  SMT 求解器判不了。二维的覆盖性还要用 covers: 声明输出地址空间、用 tiles: 说明每个
  坐标由哪条轴的 tile 铺满（覆盖性里的存在量词由它给出显式见证）。
"""
from .frontend import translate_kernels, translate_triton, verify_triton
from .model import Access, TritonError, TritonProgram
from .spec import parse_module_spec, parse_spec
from .syntax import find_kernel, find_kernels
from .translator import Translator

__all__ = ["Access", "Translator", "TritonError", "TritonProgram", "find_kernel", "find_kernels", "parse_module_spec", "parse_spec", "translate_kernels", "translate_triton", "verify_triton"]
