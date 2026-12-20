"""前端的数据模型与常量：异常、访存记录、翻译结果、规约键、运算符表、求和函数的声明。"""

import ast
from dataclasses import dataclass, field


class TritonError(Exception):
    pass


@dataclass
class Access:
    kind: str            # 'load' | 'store'
    ptr: str             # 指针参数名
    index: str           # 绝对地址表达式（Boogie++ 文本）
    mask: str | None     # 启用条件（Boogie++ 布尔文本），无掩码时为 None
    line: int = 0        # 内核源码里的行号
    path: tuple = ()     # 到达这次访存要经过的分支条件（Boogie++ 布尔文本）
    offset: str = ""     # 相对指针的偏移（Boogie++ 文本，不含指针参数本身）
    support: frozenset = None   # 这次写入依赖哪些 (pid, lane) 变量；None 表示全都依赖
    value: str = ""             # 写入的值（原子加用），内联文本
    seg: int = 0                # 第几段（barrier 之间的代码是同一段，tl.debug_barrier 之后加一）
    op: str = ""                # 原子操作的名字（add / max / min）；非原子操作为空
    in_loop: bool = False       # 这次写入是否在 for 循环里
    mask_node: object = None    # 掩码的语法树（逐 lane 翻译时记下；release: 抬升时按不变式的规则展开）
    ordering: bool = False      # 原子操作带不带 release 语义（sem=release / acq_rel，scope=gpu / sys）
    cs: bool = False            # 这次访存是否在临界区里（获取锁之后、释放锁之前）
    peer: object = None         # 访问的是哪个 rank 的内存（symm_at 的目标）；None 是本 rank
    scope: str = "gpu"          # 原子操作的 scope（cta / gpu / sys）


@dataclass
class Wait:
    """一次自旋等待：while tl.load(ptr + off) == value: pass（或 !=）。"""
    ptr: str
    index: str            # 绝对地址表达式（Boogie++ 文本）
    offset: str           # 相对指针的偏移
    op: str               # 循环条件里的比较："==" 或 "!="
    value: int            # 循环条件里的整数常量
    line: int = 0
    path: tuple = ()      # 到达这次等待要经过的分支条件
    position: int = 0     # 这条路径上它之前有几次访存（内联重放里用）
    ordering: bool = False  # 是不是带 acquire 语义的原子读（普通的 tl.load 没有顺序保证）
    scope: str = "gpu"      # 原子读的 scope（cta / gpu / sys）


@dataclass
class TritonProgram:
    name: str
    procedures: list = field(default_factory=list)   # [(过程名, Boogie++ 源码)]
    notes: list = field(default_factory=list)        # 信任边界与未验证项
    spec: dict = field(default_factory=dict)         # docstring 里解析出的规约
    lines: dict = field(default_factory=dict)        # 过程名 -> {生成代码行号: 内核源码行号}
    trace: list = field(default_factory=list)        # 逐 lane 过程的执行轨迹，用来在反例上定位失败的断言
    overflow: str = None                             # 溢出检查用的机器整数宽度（int32 / int64）
    store_line: int = 0                              # 第一条 tl.store 的行号
    reads: set = field(default_factory=set)          # 读取过的指针参数
    writes: set = field(default_factory=set)         # 写入过的指针参数（含原子操作）
    traces: dict = field(default_factory=dict)       # 逐 lane 过程名 -> 执行轨迹
    store_lines: dict = field(default_factory=dict)  # 逐 lane 过程名 -> 第一条 tl.store 的行号
    overflows: dict = field(default_factory=dict)    # 逐 lane 过程名 -> 溢出检查宽度
    grids: dict = field(default_factory=dict)         # 逐 lane 过程名 -> {网格变量名: 上界文本}
    atomic_lines: dict = field(default_factory=dict)  # 逐 lane 过程名 -> 原子加读-改-写语句的行号
    signature: dict = field(default_factory=dict)      # 内核名 -> [[参数名, ptr | constexpr | scalar], ...]
    graphs: dict = field(default_factory=dict)         # 内核名 -> 先后顺序图（concurrency.Graph）
    labels: dict = field(default_factory=dict)         # 旁条件过程名 -> 它检查的是什么（写进验证报告）
    atomic_reads: dict = field(default_factory=dict)   # 逐 lane 过程名 -> [(旧值变量, 内存图, 地址文本)]
    releases: list = field(default_factory=list)       # 本内核里的置位（更晚阶段的内核等它）：见 frontend._translate_kernel
    ensures_texts: list = field(default_factory=list)  # 逐 lane 过程的后条件（Boogie++ 文本）：集合通信算子把它带给下一个内核
    grid: dict = field(default_factory=dict)           # 网格变量名 -> 上界文本


SPEC_KEYS = {"requires", "ensures", "assumes", "size", "const", "pointers", "covers", "tiles",
             "overflow", "invariant", "disjoint", "dtype", "barrier", "release", "locks",
             "lock_invariant"}


OVERFLOW_RANGES = {"int32": (-2147483648, 2147483648),
                   "int64": (-9223372036854775808, 9223372036854775808)}


BIN_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "div", ast.Mod: "mod",
           ast.Div: "/"}


CMP_OPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
           ast.Eq: "==", ast.NotEq: "!="}


# f32 -> f32 的数学函数（tl.exp 之类）：按未解释函数建模，没有公理
MATH_FUNCS = ("exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "erf", "sin", "cos",
              "floor", "ceil")


# 规约里的 sum(p, a, b)：未解释函数 __sumi / __sumf 及其"展开一步"的版本 __sumi1 / __sumf1。
# 递归出现的位置用另一个符号，只在需要的地方用桥接等式接上，避免求解器无限展开。
SUM_NAMES = {"int": ("__sumi", "__sumi1"), "f32": ("__sumf", "__sumf1")}


_F32_SUM_FUNCS = ("function __fadd(a: f32, b: f32): f32;\n"
                  "function __sumf(m: [int]f32, lo: int, hi: int): f32;\n"
                  "function __sumf1(m: [int]f32, lo: int, hi: int): f32;\n")


SUM_DECLS = {
    "int": ("function __sumi(m: [int]int, lo: int, hi: int): int;\n"
            "function __sumi1(m: [int]int, lo: int, hi: int): int;\n"
            "axiom forall m: [int]int, lo: int :: __sumi(m, lo, lo) == 0;\n"
            "axiom forall m: [int]int, lo: int, hi: int :: lo < hi ==>"
            " __sumi(m, lo, hi) == __sumi1(m, lo, hi - 1) + m[hi - 1];\n"),
    # f32 的求和按未解释函数 __fadd 建模：它对任何二元函数都成立，IEEE 加法是其中一例，
    # 所以不需要求解器去推理浮点舍入；相等用 samebits（逐位相同），NaN 也不会出岔子
    "f32": (_F32_SUM_FUNCS +
            "axiom forall m: [int]f32, lo: int :: samebits(__sumf(m, lo, lo), 0.0);\n"
            "axiom forall m: [int]f32, lo: int, hi: int :: lo < hi ==>"
            " samebits(__sumf(m, lo, hi), __fadd(__sumf1(m, lo, hi - 1), m[hi - 1]));\n"),
}

_F32_SUM_AXIOM = ("assume forall lo: int :: samebits(__sumf({m}, lo, lo), 0.0);\n"
                  "assume forall lo: int, hi: int :: lo < hi ==>"
                  " samebits(__sumf({m}, lo, hi), __fadd(__sumf1({m}, lo, hi - 1), {m}[hi - 1]));\n")


def f32_sum_decls(arrays=None):
    """f32 求和的函数声明，以及公理（过程体开头的 assume）。返回 (声明, assume 列表)。

    arrays 是程序里实际当第一个参数用的内存图名字：公理逐个内存图给出，不对"所有内存图"量化——
    带内存图量词的公理会让 Z3 在证伪错误的和时超时（实测 15 秒仍未出结果），逐个给出后同样的
    反例 0.01 秒就找到。内存图是过程参数，公理里不能引用，所以写成过程体开头的 assume。
    arrays 为 None（第一个参数不是简单名字）时退回对所有内存图量化的全局公理。
    """
    if arrays is None:
        return SUM_DECLS["f32"], []
    return _F32_SUM_FUNCS, [_F32_SUM_AXIOM.format(m=name) for name in sorted(arrays)]
