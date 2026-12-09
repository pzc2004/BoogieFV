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
- 语句：赋值、if/else、tl.load、tl.store、tl.atomic_add、tl.where、pass、
  for k in range(...)（必须给出 invariant: 提示；循环体里可以 tl.store，但地址和掩码不能
  依赖循环变量或循环里赋值的变量；循环体里读取的指针不能再被写入）。
- 表达式：+ - *、// 和 %（除数必须是正整数常量）、一元负号、比较、and/or/not、
  tl.program_id(axis=0/1)、tl.arange(0, BLOCK) 及其 [:, None] / [None, :] 下标
  （二维内核里裸的 tl.arange 只能单独用于一维的地址、掩码或值）、
  tl.full、tl.maximum / tl.minimum、tl.max / tl.min / tl.sum（沿一条轴归约，参数必须直接是
  不带掩码的 tl.load 的结果）；规约里可以用 all(条件 for j in range(a, b)) 和
  any(...) 写有界量词，用 sum(p, a, b) 表示 p[a] + … + p[b-1]。
- 指针的元素类型默认是 int；dtype: <指针> = f32 声明为 IEEE 754 单精度浮点。f32 值支持
  + - * /（就近舍入）、比较、tl.where、tl.maximum / tl.minimum（按 maxNum / minNum）、
  tl.full、tl.atomic_add；浮点 tile 的 tl.max / tl.min 暂不支持。整数字面量可以直接出现在
  f32 表达式里（x * 2），int 变量不行。
- tl.atomic_add 只验证内存安全：越界，以及它与非原子读写之间没有冲突。两个原子操作之间
  允许冲突。原子写入的指针的最终内容、原子操作的返回值都取决于调度顺序，不能出现在规约里。
- 规约写在 docstring 里：requires / ensures / assumes / size / const / pointers /
  covers / tiles / overflow / invariant / disjoint / dtype，其中 read(p, off) / old_read(p, off) 表示读 p+off 处的元素。
  requires 可以引用内核变量（mask、offsets 等），但只能是第一次 tl.load 之前定义的。
- 每个指针参数在每条路径上最多写一次；旁条件按分支组合逐条路径生成。
- 二维内核的步长必须用 const: 固定：符号步长下地址是不重叠与覆盖性变成非线性约束，
  SMT 求解器判不了。二维的覆盖性还要用 covers: 声明输出地址空间、用 tiles: 说明每个
  坐标由哪条轴的 tile 铺满（覆盖性里的存在量词由它给出显式见证）。
"""
import ast
import math
import re
import struct
from dataclasses import dataclass, field
from fractions import Fraction

from .ast_nodes import (And, BinOp, BitsEq, BoolLit, Cmp, FloatLit, FloatPred, Imp, Not, Num, Or,
                        Select, Var)
from .boogie_parser import BoogieParser
from .parser import ParseError
from .solver import parse_array_model
from .speclock import SpecLockError, source_hash, triton_spec_hash
from .vcgen import VC
from .verify import Report, verify_source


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


SPEC_KEYS = {"requires", "ensures", "assumes", "size", "const", "pointers", "covers", "tiles",
             "overflow", "invariant", "disjoint", "dtype"}
OVERFLOW_RANGES = {"int32": (-2147483648, 2147483648),
                   "int64": (-9223372036854775808, 9223372036854775808)}
BIN_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "div", ast.Mod: "mod",
           ast.Div: "/"}
CMP_OPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
           ast.Eq: "==", ast.NotEq: "!="}

# 规约里的 sum(p, a, b)：未解释函数 __sumi / __sumf 及其"展开一步"的版本 __sumi1 / __sumf1。
# 递归出现的位置用另一个符号，只在需要的地方用桥接等式接上，避免求解器无限展开。
SUM_NAMES = {"int": ("__sumi", "__sumi1"), "f32": ("__sumf", "__sumf1")}
SUM_DECLS = {
    "int": ("function __sumi(m: [int]int, lo: int, hi: int): int;\n"
            "function __sumi1(m: [int]int, lo: int, hi: int): int;\n"
            "axiom forall m: [int]int, lo: int :: __sumi(m, lo, lo) == 0;\n"
            "axiom forall m: [int]int, lo: int, hi: int :: lo < hi ==>"
            " __sumi(m, lo, hi) == __sumi1(m, lo, hi - 1) + m[hi - 1];\n"),
    "f32": ("function __sumf(m: [int]f32, lo: int, hi: int): f32;\n"
            "function __sumf1(m: [int]f32, lo: int, hi: int): f32;\n"
            "axiom forall m: [int]f32, lo: int :: __sumf(m, lo, lo) == 0.0;\n"
            "axiom forall m: [int]f32, lo: int, hi: int :: lo < hi ==>"
            " __sumf(m, lo, hi) == __sumf1(m, lo, hi - 1) + m[hi - 1];\n"),
}


def _unit_step(offset: str, lane: str) -> bool:
    """偏移表达式里 lane 是否恰好作为最外层加法的一项出现（步长为 1、没有乘法也没有减法）。"""
    try:
        node = ast.parse(offset, mode="eval").body
    except SyntaxError:
        return False
    terms = []

    def collect(n):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            collect(n.left)
            collect(n.right)
        else:
            terms.append(n)

    collect(node)
    if any(isinstance(t, ast.BinOp) and isinstance(t.op, ast.Sub) for t in terms):
        return False
    bare = [t for t in terms if isinstance(t, ast.Name) and t.id == lane]
    if len(bare) != 1:
        return False
    return not any(lane in {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
                   for t in terms if t is not bare[0])


def _func_name(func) -> str:
    if isinstance(func, ast.Attribute):
        base = func.value.id if isinstance(func.value, ast.Name) else "?"
        return f"{base}.{func.attr}"
    if isinstance(func, ast.Name):
        return func.id
    return "?"


def _is_triton_jit(decorator) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    return isinstance(target, ast.Attribute) and target.attr == "jit"


def _is_constexpr(annotation) -> bool:
    return (isinstance(annotation, ast.Attribute) and annotation.attr == "constexpr"
            and isinstance(annotation.value, ast.Name) and annotation.value.id == "tl")


def find_kernels(tree) -> list:
    return [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and any(_is_triton_jit(d) for d in n.decorator_list)]


def find_kernel(tree) -> ast.FunctionDef:
    kernels = find_kernels(tree)
    if len(kernels) != 1:
        raise TritonError("需要恰好一个 @triton.jit 内核")
    return kernels[0]


def parse_module_spec(doc: str) -> dict:
    """文件级规约（模块 docstring）：launch: 声明启动顺序，disjoint: 声明不同内核的缓冲区互不重叠。

    launch: a; b c; d   分号分隔阶段，阶段之间顺序执行；同一阶段里的内核并发执行。
    disjoint: a.out_ptr b.x_ptr   缓冲区写成 <内核名>.<指针参数>。
    """
    spec = {"launch": [], "disjoint": []}
    for raw in (doc or "").splitlines():
        line = raw.strip()
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key, rest = key.strip(), rest.strip()
        if key == "launch":
            for phase in rest.split(";"):
                names = phase.replace(",", " ").split()
                if names:
                    spec["launch"].append(names)
        elif key == "disjoint":
            names = rest.replace(",", " ").split()
            if len(names) < 2:
                raise TritonError("disjoint: 至少列出两个缓冲区（写成 <内核名>.<指针参数>）")
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    spec["disjoint"].append(sorted((names[i], names[j])))
    return spec


def _uses_two_d(kernel) -> bool:
    """内核里出现了带下标的 tl.arange（[:, None] / [None, :]）就算二维。"""
    for node in ast.walk(kernel):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call) \
                and _func_name(node.value.func) == "tl.arange":
            return True
    return False


def parse_spec(doc: str) -> dict:
    spec = {"requires": [], "ensures": [], "assumes": [], "size": {}, "const": {},
            "pointers": None, "covers": {}, "tiles": {}, "overflow": None, "invariant": [],
            "disjoint": [], "dtype": {}}
    for raw in (doc or "").splitlines():
        line = raw.strip()
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key, rest = key.strip(), rest.strip()
        head = key.split()[0] if key else ""
        if head == "invariant":   # invariant: <表达式>，或 invariant <循环变量>: <表达式>
            name = key[len(head):].strip()
            if not rest:
                raise TritonError("invariant 行需要写成 invariant: <表达式> 或 invariant <循环变量>: <表达式>")
            spec["invariant"].append((name or None, rest))
            continue
        if key not in SPEC_KEYS:
            continue
        if key in ("requires", "ensures", "assumes"):
            spec[key].append(rest)
        elif key in ("size", "const"):
            if "=" not in rest:
                raise TritonError(f"{key}: 行需要写成 名字 = 表达式")
            name, expr = rest.split("=", 1)
            name, expr = name.strip(), expr.strip()
            spec[key][name] = int(expr) if key == "const" else expr
        elif key == "covers":
            if "=" not in rest or " where " not in rest:
                raise TritonError("covers: 行需要写成 <指针> = <地址表达式> where <下标范围>")
            lhs, cond = rest.split(" where ", 1)
            name, expr = lhs.split("=", 1)
            spec["covers"][name.strip()] = (expr.strip(), cond.strip())
        elif key == "overflow":
            spec["overflow"] = rest
        elif key == "dtype":
            if "=" not in rest:
                raise TritonError("dtype: 行需要写成 <指针> = f32")
            name, ty = (part.strip() for part in rest.split("=", 1))
            if ty not in ("f32", "int"):
                raise TritonError(f"dtype: 只支持 f32 和 int，遇到 {ty!r}")
            spec["dtype"][name] = ty
        elif key == "disjoint":
            names = rest.replace(",", " ").split()
            if len(names) < 2:
                raise TritonError("disjoint: 至少列出两个指针")
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    spec["disjoint"].append((names[i], names[j]))
        elif key == "tiles":
            for item in rest.split(","):
                if "=" not in item:
                    raise TritonError("tiles: 行需要写成 <坐标> = <tile 偏移>, ...")
                name, expr = item.split("=", 1)
                spec["tiles"][name.strip()] = expr.strip()
        else:
            spec["pointers"] = rest.replace(",", " ").split()
    return spec


def _is_full_slice(node) -> bool:
    return (isinstance(node, ast.Slice) and node.lower is None
            and node.upper is None and node.step is None)


def _is_none(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _subscript_axis(slice_node) -> int:
    """[:, None] 标第 0 维，[None, :] 标第 1 维。"""
    if isinstance(slice_node, ast.Tuple) and len(slice_node.elts) == 2:
        first, second = slice_node.elts
        if _is_full_slice(first) and _is_none(second):
            return 0
        if _is_none(first) and _is_full_slice(second):
            return 1
    raise TritonError("下标只支持 [:, None]（第 0 维）和 [None, :]（第 1 维）")


def _broadcast(a: tuple, b: tuple) -> tuple:
    """按 NumPy 规则右对齐广播；形状里放的是长度文本，只用于比较。"""
    if len(a) != len(b) and min(len(a), len(b)) > 0:
        raise TritonError("一维 tile 与二维 tile 混用时 Triton 按右对齐广播；"
                          "请给 tl.arange 写上 [:, None] 或 [None, :]")
    n = max(len(a), len(b))
    pa = (1,) * (n - len(a)) + a
    pb = (1,) * (n - len(b)) + b
    out = []
    for x, y in zip(pa, pb):
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            raise TritonError(f"形状无法广播：{a} 与 {b}")
    return tuple(out)


def _loop_header(node):
    """for k in range(lo, hi, step) -> (变量名, 下界节点, 上界节点, 步长)。步长必须是正整数常量。"""
    if node.orelse:
        raise TritonError("for 不支持 else")
    if not isinstance(node.target, ast.Name):
        raise TritonError("for 的循环变量必须是单个变量")
    call = node.iter
    if not (isinstance(call, ast.Call) and _func_name(call.func) == "range"):
        raise TritonError("只支持 for k in range(...)")
    args = call.args
    if len(args) == 1:
        lo, hi, step = ast.Constant(value=0), args[0], ast.Constant(value=1)
    elif len(args) == 2:
        lo, hi, step = args[0], args[1], ast.Constant(value=1)
    elif len(args) == 3:
        lo, hi, step = args[0], args[1], args[2]
    else:
        raise TritonError("range 最多三个参数")
    if not (isinstance(step, ast.Constant) and isinstance(step.value, int)
            and not isinstance(step.value, bool) and step.value > 0):
        raise TritonError("range 的步长必须是正整数常量")
    return node.target.id, lo, hi, step.value


def _assigned_names(stmts):
    """语句序列里被赋值的变量名（按出现顺序），包含分支和嵌套循环里的。"""
    names = []

    def add(name):
        if name not in names:
            names.append(name)

    def walk(body):
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        add(target.id)
                    else:
                        raise TritonError("只支持给单个变量赋值")
            elif isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.target, ast.Name):
                    add(stmt.target.id)
                else:
                    raise TritonError("只支持对单个变量做增量赋值")
            elif isinstance(stmt, ast.If):
                walk(stmt.body)
                walk(stmt.orelse)
            elif isinstance(stmt, ast.For):
                if isinstance(stmt.target, ast.Name):
                    add(stmt.target.id)
                walk(stmt.body)

    walk(stmts)
    return names


def _path_decisions(stmts, limit=16):
    """枚举内核体的全部分支组合。每条路径是一串 True/False，顺序与重放时遇到 if 的顺序一致。"""
    results = [[]]
    for stmt in stmts:
        if isinstance(stmt, ast.For):
            expanded = []
            for prefix in results:
                for tail in _path_decisions(stmt.body):
                    expanded.append(prefix + tail)
            results = expanded
            if len(results) > limit:
                raise TritonError(f"分支组合超过 {limit} 条")
        elif isinstance(stmt, ast.If):
            expanded = []
            for prefix in results:
                for decision in (True, False):
                    branch = stmt.body if decision else stmt.orelse
                    for tail in _path_decisions(branch):
                        expanded.append(prefix + [decision] + tail)
            results = expanded
            if len(results) > limit:
                raise TritonError(f"分支组合超过 {limit} 条")
    return results


def _free_names(node) -> list:
    return sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name)})


def _float_text(value: float) -> str:
    """Python 浮点常量在 Boogie++ 里的写法：先取成 f32，再写出能还原它的最短十进制。"""
    if math.isnan(value) or math.isinf(value):
        raise TritonError("不支持 inf / nan 字面量")
    try:
        return repr(struct.unpack("<f", struct.pack("<f", value))[0])
    except OverflowError:
        raise TritonError(f"浮点字面量 {value!r} 超出 f32 的范围")


# ---- 反例重放用的 f32 算术：有限值用 Fraction 精确表示，无穷用 math.inf，NaN 用 float("nan") ----

def _is_nan(x) -> bool:
    return isinstance(x, float) and x != x


def _is_inf(x) -> bool:
    return isinstance(x, float) and math.isinf(x)


def _f32(x: Fraction):
    """把有理数按就近舍入（ties-to-even）取成 f32 的精确值；超出范围返回无穷。"""
    if x == 0:
        return Fraction(0)
    sign = -1 if x < 0 else 1
    x = abs(x)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2) ** e:
        e -= 1
    elif x >= Fraction(2) ** (e + 1):
        e += 1
    quantum = Fraction(1, 1 << 149) if e < -126 else Fraction(2) ** (e - 23)
    result = round(x / quantum) * quantum      # round 对 Fraction 是 ties-to-even
    if result >= Fraction(2) ** 128:
        return math.inf if sign > 0 else -math.inf
    return sign * result


def _parse_f32_text(text):
    """反例里 f32 值的文本（见 solver.float_text）还原成 Fraction / 无穷 / NaN。"""
    if text in ("NaN", "nan"):
        return float("nan")
    if text in ("inf", "+inf", "-inf"):
        return math.inf if not text.startswith("-") else -math.inf
    return Fraction(float(text))


def _fadd(a, b):
    if _is_nan(a) or _is_nan(b):
        return float("nan")
    if _is_inf(a) and _is_inf(b):
        return float("nan") if (a > 0) != (b > 0) else a
    if _is_inf(a):
        return a
    if _is_inf(b):
        return b
    return _f32(a + b)


def _fmul(a, b):
    if _is_nan(a) or _is_nan(b) or (_is_inf(a) and b == 0) or (_is_inf(b) and a == 0):
        return float("nan")
    sign = -math.inf if (a < 0) != (b < 0) else math.inf
    if _is_inf(a) or _is_inf(b):
        return sign
    return _f32(a * b)


def _fdiv(a, b):
    if _is_nan(a) or _is_nan(b) or (_is_inf(a) and _is_inf(b)) or (a == 0 and b == 0):
        return float("nan")
    sign = -math.inf if (a < 0) != (b < 0) else math.inf
    if _is_inf(a) or b == 0:
        return sign
    if _is_inf(b):
        return Fraction(0)
    return _f32(a / b)


class Translator:
    """把内核体翻译成 Boogie++ 语句；inline=True 时不产生语句，只记录展开后的表达式。

    每个 tile 值都表示成"第 (lane0, lane1) 个元素"的标量表达式，同时记下形状，
    用来检查广播是否合法。
    """

    def __init__(self, pointers, consts, sizes, inline=False, two_d=False,
                 freeze_at_load=False, decisions=None, overflow=None,
                 invariants=None, single_loop=True, preconditions=None,
                 disjoint_facts=None, dtypes=None, float_check=False):
        self.pointers = pointers
        self.consts = consts
        self.sizes = sizes
        self.dtypes = dict(dtypes or {})       # 指针参数名 -> "f32"（缺省是 int）
        self.view_ptrs = set()                 # ensures 里通过只读视图 mem_r / memf_r 读取的指针
        self.used_sums = set()                 # 用到的求和函数："int" / "f32"
        self.sum_ptrs = set()                  # tl.sum 的输入指针与规约里 sum(p, a, b) 的指针
        self.bridges = []                      # tl.sum 循环体里 assume 的桥接等式（只用于说明）
        self.atomic_ptrs = set()               # 被 tl.atomic_add 写入的指针
        self.atomic_total = ""                 # 原子加的总 lane 数：n_programs0 * BLOCK
        self.float_check = float_check         # 浮点溢出检查：每个浮点运算的结果必须是有限值
        self.inline = inline
        self.two_d = two_d
        # freeze_at_load：内联重放到第一次 tl.load / tl.where 为止，之后的变量不再定义。
        # requires 用它：前条件只能引用"读内存之前"就能算出来的内核变量。
        self.freeze_at_load = freeze_at_load
        self.frozen = False
        # decisions：内联重放时依次遇到 if 取哪个分支（True / False），用来逐条路径生成旁条件
        self.decisions = list(decisions or [])
        self.path_conds = []
        # overflow：(下界, 上界)。打开时每个算术运算的结果都要落在机器整数的范围内。
        self.overflow = overflow
        self.invariants = list(invariants or [])   # [(循环变量或 None, 表达式文本)]
        self.single_loop = single_loop
        self.preconditions = list(preconditions or [])   # 逐 lane 过程的前条件文本
        self.disjoint_facts = list(disjoint_facts or [])  # disjoint: 声明的区间不重叠
        self.defs = {}           # 变量名 -> (定义它的表达式, "int" | "flag")，循环入口处成立
        self.params = set()
        self.poisoned = set()      # 内联重放时跳过的循环里赋值的变量：之后不能用在地址或掩码里
        self.inline_stores = 0     # 内联重放里已经遇到几次写入
        self.tainted = set()       # 原子操作的返回值：取决于调度顺序，不能进规约
        self.loads = {}            # 变量名 -> (指针, 地址表达式节点, 掩码节点, 形状)：直接来自 tl.load 的变量
        self.support = {}          # 变量名 -> 它的值依赖哪些 (pid, lane) 变量
        self.last_support = None   # 刚算完的右值的依赖集合（tl.max / tl.min 会显式给出）
        self.inline_view = False   # 用内联方式再算一遍表达式（不产生语句）
        self.inline_env = {}       # 变量名 -> (内联文本, 形状)
        self.loop_loads = set()    # 循环体里读取过的指针
        self.loop_names = []       # 内联重放时所处的循环：循环变量与循环里赋值的变量
        self.check_poison = False  # 正在算地址、掩码或分支条件：这时不允许用上面那些变量
        self.relaxed = False       # 循环里的读取：地址可以随迭代变化，不检查
        self.spec_mode = False
        self.stmts = []       # (Boogie++ 文本, 内核源码行号)
        self.src_line = 0     # 当前正在翻译的内核语句的行号
        self.trace = []       # 执行轨迹：("assign", 变量, 表达式, "int" | "flag") / ("assert", 指针, 条件, 行号)
                              #             / ("if", 条件, then 轨迹, else 轨迹)
        self.env = {}          # Python 名字 -> (Boogie++ 文本, 'int' | 'flag' | 'formula', 形状)
        self.declared = set()
        self.temp = 0
        self.accesses = []
        self.grid = {}         # 网格变量名 -> 上界文本（__pid{k} / __lane{k}）

    # ---- 环境 ----

    def setup(self, params):
        self.params = set(params)
        for name in params:
            text = str(self.consts[name]) if name in self.consts else name
            kind = "f32" if name not in self.pointers and self.dtypes.get(name) == "f32" else "int"
            self.env[name] = (text, kind, ())
            self.inline_env[name] = (text, ())
        # 前端引入的符号量：程序号、lane 下标、启动的程序数
        for name in ("__pid0", "__pid1", "__lane0", "__lane1",
                     "n_programs0", "n_programs1"):
            self.env.setdefault(name, (name, "int", ()))

    def emit(self, line):
        if self.spec_mode:
            raise TritonError("规约里不能出现会产生临时变量的调用（如 tl.load / tl.where）")
        self.stmts.append((line, self.src_line))

    def fresh(self):
        self.temp += 1
        return f"__t{self.temp}"

    def mem(self, ptr):
        """同一种元素类型的指针共用一张内存图：地址是绝对地址，指针之间是否重叠由地址决定。"""
        return "memf" if self.dtypes.get(ptr) == "f32" else "mem"

    def old_mem(self, ptr):
        return "memf__old" if self.dtypes.get(ptr) == "f32" else "mem__old"

    def declare(self, name, ty="int"):
        if name not in self.declared:
            self.declared.add(name)
            self.emit(f"var {name}: {ty};")

    def is_float(self, node) -> bool:
        """表达式是不是 f32 值。"""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, float)
        if isinstance(node, ast.Name):
            return node.id in self.env and self.env[node.id][1] == "f32"
        if isinstance(node, ast.BinOp):
            return self.is_float(node.left) or self.is_float(node.right)
        if isinstance(node, ast.UnaryOp):
            return self.is_float(node.operand)
        if isinstance(node, ast.Subscript):
            return False
        if isinstance(node, ast.Call):
            fname = _func_name(node.func)
            if fname in ("read", "old_read"):
                return isinstance(node.args[0], ast.Name) \
                    and self.dtypes.get(node.args[0].id) == "f32"
            if fname == "tl.load":
                return bool(node.args) and self.dtypes.get(self.base_pointer(node.args[0])) == "f32"
            if fname == "sum":
                return isinstance(node.args[0], ast.Name) and self.dtypes.get(node.args[0].id) == "f32"
            if fname == "tl.where":
                return self.is_float(node.args[1]) or self.is_float(node.args[2])
            if fname in ("tl.maximum", "tl.minimum", "tl.atomic_add", "tl.full"):
                return self.is_float(node.args[1])
            if fname in ("tl.max", "tl.min", "tl.sum"):
                return self.is_float(node.args[0])
        return False

    def promote(self, node) -> str:
        """int 字面量出现在 f32 上下文里：按 Triton 的规则提升成同值的 f32。"""
        if isinstance(node, ast.Constant) and isinstance(node.value, int) \
                and not isinstance(node.value, bool):
            return _float_text(float(node.value))
        raise TritonError("int 与 f32 不能混用：整数字面量可以直接写（如 x * 2），"
                          "int 变量要先转成浮点，本前端不支持这种转换")

    def base_pointer(self, node):
        """p + off1 + off2 ... 形式的指针表达式里的指针参数名；不是这种形式时返回 None。"""
        terms = []

        def collect(n):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                collect(n.left)
                collect(n.right)
            else:
                terms.append(n)

        collect(node)
        bases = [t.id for t in terms if isinstance(t, ast.Name) and t.id in self.pointers]
        return bases[0] if len(bases) == 1 else None

    def zero(self, ty: str) -> str:
        return "0.0" if ty == "f32" else "0"

    # ---- 类型判定 ----

    def is_bool(self, node) -> bool:
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return True
        if isinstance(node, ast.Name) and node.id in self.env:
            return self.env[node.id][1] in ("flag", "formula")
        return False

    # ---- 算术表达式：返回 (文本, 形状) ----

    def eval_arith(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                return _float_text(node.value), ()
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise TritonError(f"算术表达式中不支持常量 {node.value!r}")
            return str(node.value), ()
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise TritonError(f"未定义的变量 {node.id}")
            if self.check_poison and node.id in self.poisoned:
                raise TritonError(f"循环变量或循环里赋值的变量 {node.id} 不能用在写入地址或掩码里")
            if self.inline_view and node.id in self.inline_env:
                return self.inline_env[node.id]
            text, kind, shape = self.env[node.id]
            if kind not in ("int", "f32"):
                raise TritonError(f"布尔变量 {node.id} 不能用在算术表达式里")
            return text, shape
        if isinstance(node, ast.BinOp):
            op = BIN_OPS.get(type(node.op))
            if op is None:
                raise TritonError(f"不支持的运算符 {type(node.op).__name__}")
            left, left_shape = self.eval_arith(node.left)
            right, right_shape = self.eval_arith(node.right)
            if self.is_float(node.left) or self.is_float(node.right):
                if op in ("div", "mod"):
                    raise TritonError("浮点值不支持 // 和 %，请用 /")
                if not self.is_float(node.left):
                    left = self.promote(node.left)
                if not self.is_float(node.right):
                    right = self.promote(node.right)
                result = f"({left} {op} {right})"
                self.check_finite(result)
                return result, _broadcast(left_shape, right_shape)
            if op == "/":
                raise TritonError("整数不支持 /，请用 //")
            if op in ("div", "mod") and not re.fullmatch(r"[1-9]\d*", right):
                raise TritonError(f"{op} 的除数必须是正整数常量，遇到 {right}")
            result = f"({left} {op} {right})"
            self.check_range(result)
            return result, _broadcast(left_shape, right_shape)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            text, shape = self.eval_arith(node.operand)
            if self.is_float(node.operand):
                result = f"(0.0 - {text})"
                self.check_finite(result)
                return result, shape
            self.check_range(f"(-{text})")
            return f"(-{text})", shape
        if isinstance(node, ast.Subscript):
            return self.eval_subscript(node)
        if isinstance(node, ast.Call):
            return self.eval_call(node)
        raise TritonError(f"不支持的算术表达式 {ast.dump(node)}")

    def arith(self, node) -> str:
        return self.eval_arith(node)[0]

    def check_range(self, text):
        """溢出检查：算术结果必须落在机器整数的范围内，否则机器上的回绕值与这里的数学整数不同。"""
        if not self.overflow or self.inline or self.inline_view or self.spec_mode:
            return
        lo, hi = self.overflow
        cond = f"({lo} <= {text} && {text} < {hi})"
        self.trace.append(("assert", "溢出", cond, self.src_line))
        self.emit(f"assert {cond};")

    def check_finite(self, text):
        """浮点溢出检查：运算结果必须是有限值（不能溢出成无穷，也不能是 NaN）。"""
        if not self.float_check or self.inline or self.inline_view or self.spec_mode:
            return
        cond = f"isfinite({text})"
        self.trace.append(("assert", "浮点溢出", cond, self.src_line))
        self.emit(f"assert {cond};")

    def eval_subscript(self, node):
        axis = _subscript_axis(node.slice)
        value = node.value
        if isinstance(value, ast.Call) and _func_name(value.func) == "tl.arange":
            length = self._arange_length(value)
            return self._lane(axis, length), ((length, 1) if axis == 0 else (1, length))
        raise TritonError("下标只能用在 tl.arange 上：tile 变量的下标会改变每个 lane 取到的元素，"
                          "本前端不支持")

    def _arange_length(self, call) -> str:
        if len(call.args) != 2:
            raise TritonError("tl.arange 需要两个参数")
        start, end = call.args
        if not (isinstance(start, ast.Constant) and start.value == 0):
            raise TritonError("只支持 tl.arange(0, BLOCK)")
        return self.arith(end)

    def _lane(self, axis: int, length: str) -> str:
        name = f"__lane{axis}"
        previous = self.grid.get(name)
        if previous is None:
            self.grid[name] = length
        elif previous != length:
            raise TritonError(f"第 {axis} 维出现了两个不同的长度：{previous} 与 {length}")
        return name

    # ---- 布尔表达式：返回 (文本, 形状) ----

    def eval_bool(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return ("true" if node.value else "false"), ()
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("all", "any"):
            return self.eval_quantifier(node.func.id, node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("isnan", "isinf", "isfinite"):
            if len(node.args) != 1 or not self.is_float(node.args[0]):
                raise TritonError(f"{node.func.id} 需要一个 f32 参数")
            text, shape = self.eval_arith(node.args[0])
            return f"{node.func.id}({text})", shape
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "samebits":
            if len(node.args) != 2 or not all(self.is_float(arg) for arg in node.args):
                raise TritonError("samebits 需要两个 f32 参数")
            left, left_shape = self.eval_arith(node.args[0])
            right, right_shape = self.eval_arith(node.args[1])
            return f"samebits({left}, {right})", _broadcast(left_shape, right_shape)
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise TritonError(f"未定义的变量 {node.id}")
            if self.check_poison and node.id in self.poisoned:
                raise TritonError(f"循环变量或循环里赋值的变量 {node.id} 不能用在写入地址或掩码里")
            if self.inline_view and node.id in self.inline_env:
                return self.inline_env[node.id]
            text, kind, shape = self.env[node.id]
            if kind == "flag":
                return f"({text} == 1)", shape
            if kind == "formula":
                return text, shape
            raise TritonError(f"变量 {node.id} 不是布尔值，不能当条件")
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise TritonError("不支持链式比较")
            op = CMP_OPS.get(type(node.ops[0]))
            if op is None:
                raise TritonError(f"不支持的比较运算符 {type(node.ops[0]).__name__}")
            if self.is_bool(node.left) and self.is_bool(node.comparators[0]):
                # 布尔量之间只支持 == 和 !=，展开成等价
                left, left_shape = self.eval_bool(node.left)
                right, right_shape = self.eval_bool(node.comparators[0])
                same = f"(({left}) ==> ({right})) && (({right}) ==> ({left}))"
                if op == "==":
                    return f"({same})", _broadcast(left_shape, right_shape)
                if op == "!=":
                    return f"!({same})", _broadcast(left_shape, right_shape)
                raise TritonError(f"布尔量之间只支持 == 和 !=，不支持 {op}")
            left, left_shape = self.eval_int_view(node.left)
            right, right_shape = self.eval_int_view(node.comparators[0])
            if self.is_float(node.left) or self.is_float(node.comparators[0]):
                if not self.is_float(node.left):
                    left = self.promote(node.left)
                if not self.is_float(node.comparators[0]):
                    right = self.promote(node.comparators[0])
            return f"({left} {op} {right})", _broadcast(left_shape, right_shape)
        if isinstance(node, ast.BoolOp):
            op = "&&" if isinstance(node.op, ast.And) else "||"
            parts = [self.eval_bool(v) for v in node.values]
            shape = ()
            for _, part_shape in parts:
                shape = _broadcast(shape, part_shape)
            return "(" + f" {op} ".join(text for text, _ in parts) + ")", shape
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            text, shape = self.eval_bool(node.operand)
            return f"!({text})", shape
        raise TritonError(f"不支持的布尔表达式 {ast.dump(node)}")

    def boolean(self, node) -> str:
        return self.eval_bool(node)[0]

    def auto_invariants(self, loop_names: set, writes_mem: bool) -> list:
        """循环里一直成立、不用人写的事实：循环之前变量的定义式、前条件、布尔 tile 的 0/1 范围。

        loop_names 是循环体里会赋值的变量（含循环变量）；循环体写内存时，涉及内存的前条件
        （mem == mem__old）不再成立，换成 disjoint: 声明的区间不重叠。
        """
        def mentions(text):
            return bool(loop_names & set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)))

        out = []
        for name, (text, kind) in self.defs.items():
            if name in loop_names or mentions(text):
                continue
            if kind == "flag":
                out.append(f"((({text})) ==> (({name} == 1))) && ((({name} == 1)) ==> (({text})))")
            elif kind == "f32":
                out.append(f"samebits({name}, {text})")   # NaN 与自身 == 不成立，要比逐位相同
            else:
                out.append(f"({name} == {text})")
        out += [text for text in self.preconditions
                if not mentions(text)
                and not (writes_mem and re.search(r"\bmemf?(__old)?\b", text))]
        if writes_mem:
            out += self.disjoint_facts
        out += [f"({text} == 0 || {text} == 1)"
                for text, kind, _ in self.env.values() if kind == "flag"]
        return out

    def eval_reduce(self, node, fname):
        """tl.max / tl.min / tl.sum(x, axis=d)：展开成循环。

        x 必须直接来自不带掩码的 tl.load（掩码外的值在不变式里表达不了）。每个 lane 各自算一遍。
        结果与 Triton 一致，去掉被归约的那一维：一维 tile 归约成标量，二维 tile 归约成一行或一列。
        要写回二维地址，需要给结果加下标补维，而 tile 变量的下标本前端不支持。
        max / min 的不变式用有界量词；sum 的不变式用未解释函数 __sumi / __sumf。
        """
        if len(node.args) < 1:
            raise TritonError(f"{fname} 需要 (tile, axis)")
        src = node.args[0]
        axis_node = node.args[1] if len(node.args) > 1 else self.keyword(node, "axis")
        if not (isinstance(axis_node, ast.Constant) and isinstance(axis_node.value, int)
                and not isinstance(axis_node.value, bool)):
            raise TritonError(f"{fname} 的 axis 必须是整数常量")
        axis = axis_node.value
        if not isinstance(src, ast.Name):
            raise TritonError(f"{fname} 的参数必须直接是 tl.load 的结果（先赋给变量）")
        if self.is_float(src):
            raise TritonError(f"{fname} 暂不支持浮点 tile：带量词的不变式或公理在浮点理论下求解器判不了")
        if src.id not in self.loads:
            raise TritonError(f"{fname} 的参数必须直接是 tl.load 的结果（先赋给变量）")
        ptr, arg_node, mask_node, x_shape = self.loads[src.id]
        if mask_node is not None:
            raise TritonError(f"{fname} 的输入 {src.id} 带掩码：不变式里表达不了掩码外的值，"
                              f"请保证整个 tile 在界内")
        if axis < 0 or axis >= len(x_shape):
            raise TritonError(f"{fname} 的 axis={axis} 超出 tile 的维数")
        lane = f"__lane{axis}"
        if lane not in self.grid:
            raise TritonError(f"{fname} 的 axis={axis}：tile 没有这一维")
        shape = tuple(d for i, d in enumerate(x_shape) if i != axis)   # 与 Triton 一致：去掉这一维
        # 结果只依赖把 lane 换成循环变量 j 之后读到的那些元素，与被归约的 lane 无关
        ty = "f32" if self.is_float(src) else "int"
        replaying = self.inline or self.inline_view   # 内联重放：不产生语句，只给出依赖集合
        self.inline_view = True
        try:
            _ptr, index, _index_shape, offset = self.pointer_expr(arg_node)
        finally:
            self.inline_view = False
        self.last_support = self.expr_support(index, arg_node) - {lane}
        if replaying:
            if src.id not in self.env:
                raise TritonError(f"未定义的变量 {src.id}")
            return self.zero(ty), shape
        if self.spec_mode:
            raise TritonError(f"{fname} 不能出现在规约里")
        bound = self.grid[lane]
        is_max = fname == "tl.max"
        identity = "-2147483648" if is_max else "2147483647"
        better = ">" if is_max else "<"
        res, k, tmp = self.fresh(), self.fresh(), self.fresh()

        def at(var):
            return _substitute(index, {lane: var})

        if fname == "tl.sum":
            return self._sum_loop(ptr, offset, lane, bound, shape, ty, res, k, tmp, at)
        self.emit(f"var {res}: int;")
        self.emit(f"var {k}: int;")
        self.emit(f"var {tmp}: int;")
        self.emit(f"{res} := {identity};")
        self.emit(f"{k} := 0;")
        self.emit(f"while ({k} < {bound})")
        self.emit(f"  invariant 0 <= {k} && {k} <= {bound};")
        size = self.sizes.get(ptr)
        if size is not None:
            self.emit(f"  invariant forall j: int :: 0 <= j && j < {bound} ==>"
                      f" 0 <= {at('j')} - {ptr} && {at('j')} - {ptr} < {size};")
        self.emit(f"  invariant {res} {better}= {identity};")
        self.emit(f"  invariant {k} == 0 ==> {res} == {identity};")
        self.emit(f"  invariant forall j: int :: 0 <= j && j < {k} ==> {res} {better}= mem[{at('j')}];")
        # 见证：要么还是初始值（所有元素都不比它更“好”），要么等于某个已经看过的元素
        self.emit(f"  invariant {k} > 0 ==> ({res} == {identity} ||"
                  f" exists j: int :: 0 <= j && j < {k} && {res} == mem[{at('j')}]);")
        for text in self.auto_invariants({res, k, tmp}, False):
            self.emit(f"  invariant {text};")
        self.emit("{")
        start = len(self.trace)
        if size is not None:
            cond = f"0 <= {at(k)} - {ptr} && {at(k)} - {ptr} < {size}"
            self.emit(f"  assert {cond};")
            self.trace.append(("assert", ptr, cond, self.src_line))
        self.emit(f"  {tmp} := mem[{at(k)}];")
        self.trace.append(("assign", tmp, f"mem[{at(k)}]", "int"))
        self.emit(f"  if ({tmp} {better} {res}) {{ {res} := {tmp}; }}")
        self.trace.append(("if", f"({tmp} {better} {res})",
                           [("assign", res, tmp, "int")], [("assign", res, res, "int")]))
        self.emit(f"  {k} := {k} + 1;")
        self.emit("}")
        body_trace = self.trace[start:]
        del self.trace[start:]
        self.trace.append(("loop", k, bound, "1", body_trace))
        return res, shape

    def _sum_loop(self, ptr, offset, lane, bound, shape, ty, res, k, tmp, at):
        """tl.sum 的循环：res 依次加上 mem[at(0)] … mem[at(bound-1)]，不变式是 res == __sum(mem, at(0), at(0) + k)。

        __sum 是未解释函数，由两条公理刻画（见 SUM_DECLS）。公理里递归出现的位置换成另一个符号
        __sum1，循环体里 assume 桥接等式 __sum1(mem, at(0), at(0) + k) == __sum(mem, at(0), at(0) + k)：
        它只把"展开一步"用到的那个参数接上，求解器不会沿着"和的前缀"无限实例化下去。
        """
        if not _unit_step(offset, lane):
            raise TritonError("tl.sum 暂只支持地址里 lane 步长为 1 的 tile")
        mem = self.mem(ptr)
        at0 = at("0")
        sum_name, sum1_name = SUM_NAMES[ty]
        self.used_sums.add(ty)
        self.sum_ptrs.add(ptr)
        bridge = f"{sum1_name}({mem}, {at0}, {at0} + {k}) == {sum_name}({mem}, {at0}, {at0} + {k})"
        self.bridges.append(bridge)
        self.emit(f"var {res}: {ty};")
        self.emit(f"var {k}: int;")
        self.emit(f"var {tmp}: {ty};")
        self.emit(f"{res} := {self.zero(ty)};")
        self.emit(f"{k} := 0;")
        self.emit(f"while ({k} < {bound})")
        self.emit(f"  invariant 0 <= {k} && {k} <= {bound};")
        size = self.sizes.get(ptr)
        if size is not None:
            self.emit(f"  invariant forall j: int :: 0 <= j && j < {bound} ==>"
                      f" 0 <= {at('j')} - {ptr} && {at('j')} - {ptr} < {size};")
        total = f"{sum_name}({mem}, {at0}, {at0} + {k})"
        self.emit(f"  invariant {f'samebits({res}, {total})' if ty == 'f32' else f'{res} == {total}'};")
        for text in self.auto_invariants({res, k, tmp}, False):
            self.emit(f"  invariant {text};")
        self.emit("{")
        start = len(self.trace)
        self.emit(f"  assume {bridge};")   # 展开一步：__sum1 在循环变量的这个参数上等于 __sum
        if size is not None:
            cond = f"0 <= {at(k)} - {ptr} && {at(k)} - {ptr} < {size}"
            self.emit(f"  assert {cond};")
            self.trace.append(("assert", ptr, cond, self.src_line))
        self.emit(f"  {tmp} := {mem}[{at(k)}];")
        self.trace.append(("assign", tmp, f"{mem}[{at(k)}]", ty))
        self.emit(f"  {res} := {res} + {tmp};")
        self.trace.append(("assign", res, f"{res} + {tmp}", ty))
        self.emit(f"  {k} := {k} + 1;")
        self.emit("}")
        body_trace = self.trace[start:]
        del self.trace[start:]
        self.trace.append(("loop", k, bound, "1", body_trace))
        return res, shape

    def eval_quantifier(self, kind, node):
        """all(条件 for j in range(a, b)) / any(...)：有界量词。"""
        if len(node.args) != 1 or not isinstance(node.args[0], ast.GeneratorExp):
            raise TritonError("all/any 只支持生成式：all(条件 for j in range(下界, 上界))")
        gen = node.args[0]
        if len(gen.generators) != 1 or gen.generators[0].ifs:
            raise TritonError("生成式只支持一个 for，且不带 if")
        comp = gen.generators[0]
        if not isinstance(comp.target, ast.Name):
            raise TritonError("生成式的循环变量必须是单个变量")
        var = comp.target.id
        if var in self.env:
            raise TritonError(f"量词变量 {var} 与已有变量重名")
        call = comp.iter
        if not (isinstance(call, ast.Call) and _func_name(call.func) == "range"
                and 1 <= len(call.args) <= 2):
            raise TritonError("生成式只支持 range(上界) 或 range(下界, 上界)")
        lo = self.arith(call.args[0]) if len(call.args) == 2 else "0"
        hi = self.arith(call.args[-1])
        self.env[var] = (var, "int", ())
        try:
            body, shape = self.eval_bool(gen.elt)
        finally:
            del self.env[var]
        if kind == "all":
            return f"(forall {var}: int :: {lo} <= {var} && {var} < {hi} ==> {body})", shape
        return f"(exists {var}: int :: {lo} <= {var} && {var} < {hi} && {body})", shape

    def eval_int_view(self, node):
        """比较运算的两侧：布尔量按 0/1 整数看待。"""
        if not self.is_bool(node):
            return self.eval_arith(node)
        if isinstance(node, ast.Constant):
            return ("1" if node.value else "0"), ()
        if isinstance(node, ast.Name):
            text, kind, shape = self.env[node.id]
            if kind == "flag":
                return text, shape
        raise TritonError("布尔表达式不能直接参与比较，请先赋给变量")

    # ---- 函数调用 ----

    def keyword(self, call, name):
        for kw in call.keywords:
            if kw.arg == name:
                return kw.value
        return None

    def pointer_expr(self, node):
        """把 p + off1 + off2 ... 形式的指针表达式拆成 (指针参数, 绝对地址文本, 形状)。"""
        terms = []

        def collect(n):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                collect(n.left)
                collect(n.right)
            else:
                terms.append(n)

        collect(node)
        bases = [t for t in terms if isinstance(t, ast.Name) and t.id in self.pointers]
        if len(bases) != 1:
            raise TritonError(f"指针表达式必须写成 <指针参数> + <偏移>（可多项相加），遇到 {ast.dump(node)}")
        ptr = bases[0].id
        shape = ()
        parts = []
        for term in terms:
            if term is bases[0]:
                continue
            if self.is_float(term):
                raise TritonError(f"地址偏移必须是整数：{ast.dump(term)} 是浮点值")
            if not self.relaxed:
                self.check_poison = True
            try:
                text, term_shape = self.eval_arith(term)
            finally:
                self.check_poison = False
            parts.append(text)
            shape = _broadcast(shape, term_shape)
        offset = " + ".join(parts)
        return ptr, f"({ptr} + {offset})", shape, offset

    def eval_mask(self, mask_node, index_shape):
        """掩码：形状要与地址一致；内联重放时不允许依赖循环变量或循环里赋值的变量。"""
        if mask_node is None:
            return None, ()
        self.check_poison = True
        try:
            mask, mask_shape = self.eval_bool(mask_node)
        finally:
            self.check_poison = False
        _broadcast(mask_shape, index_shape)
        return mask, mask_shape

    def bounds_assert(self, ptr, index, mask):
        size = self.sizes.get(ptr)
        if size is None:
            return
        cond = f"(0 <= {index} - {ptr} && {index} - {ptr} < {size})"
        text = cond if mask is None else f"({mask}) ==> {cond}"
        self.trace.append(("assert", ptr, text, self.src_line))
        self.emit(f"assert {text};")

    def eval_call(self, node):
        fname = _func_name(node.func)
        if fname == "tl.arange":
            # 裸的 tl.arange 是一维 tile，按第 0 维取值；二维内核里只能单独用于一维的地址、掩码或值
            return self._lane(0, self._arange_length(node)), (self._arange_length(node),)
        if fname == "tl.program_id":
            axis = node.args[0] if node.args else self.keyword(node, "axis")
            if not (isinstance(axis, ast.Constant) and isinstance(axis.value, int)
                    and not isinstance(axis.value, bool)):
                raise TritonError("tl.program_id 的 axis 必须是整数常量")
            if axis.value not in (0, 1):
                raise TritonError("只支持 tl.program_id(axis=0) 和 axis=1")
            name = f"__pid{axis.value}"
            self.grid.setdefault(name, f"n_programs{axis.value}")
            return name, ()
        if fname in ("read", "old_read"):
            if len(node.args) != 2:
                raise TritonError(f"{fname} 需要 (指针, 偏移) 两个参数")
            ptr = node.args[0]
            if not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
                raise TritonError(f"{fname} 的第一个参数必须是指针参数")
            index = f"({ptr.id} + {self.arith(node.args[1])})"
            mem = self.mem(ptr.id) if fname == "read" else self.old_mem(ptr.id)
            if fname == "read" and ptr.id in self.view_ptrs:
                mem = f"{mem}_r"   # 只读视图：等于写之前的内存，见 _translate_kernel
            return f"{mem}[{index}]", ()
        if fname == "tl.load":
            if not node.args:
                raise TritonError("tl.load 缺少指针参数")
            ty = "f32" if self.is_float(node) else "int"
            if self.freeze_at_load:
                self.frozen = True
                return self.zero(ty), ()
            if self.inline_view:
                _ptr, _index, index_shape, _offset = self.pointer_expr(node.args[0])
                return self.zero(ty), index_shape
            if self.inline and self.loop_names:
                # 循环里的读取：地址可以随迭代变化，不进旁条件，只记下读了哪个指针
                self.check_poison, self.relaxed = False, True
                try:
                    ptr, _index, index_shape, _offset = self.pointer_expr(node.args[0])
                finally:
                    self.relaxed = False
                self.loop_loads.add(ptr)
                return self.zero(ty), index_shape
            ptr, index, index_shape, offset = self.pointer_expr(node.args[0])
            mask_node = self.keyword(node, "mask")
            mask, mask_shape = self.eval_mask(mask_node, index_shape)
            other_node = self.keyword(node, "other")
            if other_node is not None:
                other, other_shape = self.eval_arith(other_node)
                if ty == "f32" and not self.is_float(other_node):
                    other = self.promote(other_node)
                elif ty == "int" and self.is_float(other_node):
                    raise TritonError(f"tl.load 的 other= 不能把浮点值读进 int 指针 {ptr}")
            else:
                other, other_shape = self.zero(ty), ()
            shape = _broadcast(index_shape, other_shape)
            self.accesses.append(Access("load", ptr, index, mask, self.src_line,
                                        tuple(self.path_conds), offset))
            if self.inline:
                # 内联重放里读到的值就是 mem[地址]；写过之后再读的值算不出来
                return (self.zero(ty) if self.inline_stores else f"{self.mem(ptr)}[{index}]"), shape
            self.bounds_assert(ptr, index, mask)
            tmp = self.fresh()
            self.emit(f"var {tmp}: {ty};")
            read = f"{self.mem(ptr)}[{index}]"
            if mask is None:
                self.emit(f"{tmp} := {read};")
                self.trace.append(("assign", tmp, read, ty))
            else:
                self.emit(f"if ({mask}) {{ {tmp} := {read}; }} else {{ {tmp} := {other}; }}")
                self.trace.append(("if", mask, [("assign", tmp, read, ty)],
                                   [("assign", tmp, other, ty)]))
            return tmp, shape
        if fname == "tl.where":
            if self.freeze_at_load:
                self.frozen = True
                return "0", ()
            if len(node.args) != 3:
                raise TritonError("tl.where 需要 (条件, 真值, 假值)")
            cond, cond_shape = self.eval_bool(node.args[0])
            left, left_shape = self.eval_arith(node.args[1])
            right, right_shape = self.eval_arith(node.args[2])
            if self.is_float(node.args[1]) or self.is_float(node.args[2]):
                ty = "f32"
                if not self.is_float(node.args[1]):
                    left = self.promote(node.args[1])
                if not self.is_float(node.args[2]):
                    right = self.promote(node.args[2])
            else:
                ty = "int"
            shape = _broadcast(_broadcast(left_shape, right_shape), cond_shape)
            if self.inline or self.inline_view:
                return self.zero(ty), shape
            tmp = self.fresh()
            self.emit(f"var {tmp}: {ty};")
            self.emit(f"if ({cond}) {{ {tmp} := {left}; }} else {{ {tmp} := {right}; }}")
            self.trace.append(("if", cond, [("assign", tmp, left, ty)],
                               [("assign", tmp, right, ty)]))
            return tmp, shape
        if fname == "tl.atomic_add":
            if len(node.args) < 2:
                raise TritonError("tl.atomic_add 需要 (指针, 值)")
            ptr, index, index_shape, offset = self.pointer_expr(node.args[0])
            value, value_shape = self.eval_arith(node.args[1])
            ty = "f32" if self.dtypes.get(ptr) == "f32" else "int"
            if ty == "f32" and not self.is_float(node.args[1]):
                value = self.promote(node.args[1])
            elif ty == "int" and self.is_float(node.args[1]):
                raise TritonError(f"tl.atomic_add 不能把浮点值加到 int 指针 {ptr} 上")
            shape = _broadcast(value_shape, index_shape)
            mask, mask_shape = self.eval_mask(self.keyword(node, "mask"), index_shape)
            self.accesses.append(Access("atomic", ptr, index, mask, self.src_line,
                                        tuple(self.path_conds), offset, None, value))
            if self.inline or self.inline_view:
                self.inline_stores += 1
                return self.zero(ty), shape
            self.bounds_assert(ptr, index, mask)
            tmp = self.fresh()
            self.emit(f"var {tmp}: {ty};")
            mem = self.mem(ptr)
            read, write = f"{mem}[{index}]", f"{mem}[{index}] := {tmp} + {value};"
            if mask is None:
                self.emit(f"{tmp} := {read};")
                self.emit(write)
                self.trace.append(("assign", tmp, read, ty))
            else:
                zero = self.zero(ty)
                self.emit(f"if ({mask}) {{ {tmp} := {read}; {write} }} else {{ {tmp} := {zero}; }}")
                self.trace.append(("if", mask, [("assign", tmp, read, ty)],
                                   [("assign", tmp, zero, ty)]))
            self.tainted.add(tmp)
            return tmp, shape
        if fname in ("tl.max", "tl.min", "tl.sum"):
            return self.eval_reduce(node, fname)
        if fname == "sum":
            if len(node.args) != 3:
                raise TritonError("sum 需要 (指针, 下界, 上界) 三个参数")
            ptr = node.args[0]
            if not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
                raise TritonError("sum 的第一个参数必须是指针参数")
            if self.is_float(node.args[1]) or self.is_float(node.args[2]):
                raise TritonError("sum 的下界和上界必须是整数")
            if self.dtypes.get(ptr.id) == "f32":
                raise TritonError("sum(p, a, b) 暂不支持 f32 指针：浮点求和在浮点理论下求解器判不了")
            ty = "int"
            # 下界、上界是相对指针的偏移，与 read(p, off) 一致
            lo = f"({ptr.id} + {self.arith(node.args[1])})"
            hi = f"({ptr.id} + {self.arith(node.args[2])})"
            mem = self.mem(ptr.id)
            if ptr.id in self.view_ptrs:
                mem = f"{mem}_r"   # 只读视图：等于写之前的内存
            self.used_sums.add(ty)
            self.sum_ptrs.add(ptr.id)
            return f"{SUM_NAMES[ty][0]}({mem}, {lo}, {hi})", ()
        if fname == "atomic_sum":
            if len(node.args) != 2:
                raise TritonError("atomic_sum 需要 (指针, 地址) 两个参数")
            ptr = node.args[0]
            if not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
                raise TritonError("atomic_sum 的第一个参数必须是指针参数")
            if ptr.id not in self.atomic_ptrs:
                raise TritonError(f"atomic_sum 只能用在被 tl.atomic_add 写入的指针上：{ptr.id} 没有被原子加写入")
            if self.is_float(node.args[1]):
                raise TritonError("atomic_sum 的地址必须是整数")
            return f"__asum(({ptr.id} + {self.arith(node.args[1])}), {self.atomic_total})", ()
        if fname == "tl.full":
            if len(node.args) != 3:
                raise TritonError("tl.full 需要 (形状, 值, dtype)")
            shape_node, value_node = node.args[0], node.args[1]
            if not isinstance(shape_node, (ast.Tuple, ast.List)) or not shape_node.elts:
                raise TritonError("tl.full 的形状要写成 (BLOCK,) 或 (BLOCK_M, BLOCK_N)")
            shape = tuple(self.arith(e) for e in shape_node.elts)
            if len(shape) != (2 if self.two_d else 1):
                raise TritonError("tl.full 的形状维数与内核不一致")
            text, _ = self.eval_arith(value_node)
            return text, shape
        if fname in ("tl.maximum", "tl.minimum"):
            if len(node.args) != 2:
                raise TritonError(f"{fname} 需要两个参数")
            left, left_shape = self.eval_arith(node.args[0])
            right, right_shape = self.eval_arith(node.args[1])
            if self.is_float(node.args[0]) or self.is_float(node.args[1]):
                ty = "f32"
                if not self.is_float(node.args[0]):
                    left = self.promote(node.args[0])
                if not self.is_float(node.args[1]):
                    right = self.promote(node.args[1])
            else:
                ty = "int"
            shape = _broadcast(left_shape, right_shape)
            if self.inline or self.inline_view:
                return self.zero(ty), shape
            cond = f"({left} > {right})" if fname == "tl.maximum" else f"({left} < {right})"
            tmp = self.fresh()
            self.emit(f"var {tmp}: {ty};")
            if ty == "f32":
                # maxNum / minNum：只有一个操作数是 NaN 时返回另一个，两个都是 NaN 才返回 NaN
                self.emit(f"if (isnan({left})) {{ {tmp} := {right}; }} else {{")
                self.emit(f"  if (isnan({right})) {{ {tmp} := {left}; }} else {{")
                self.emit(f"    if ({cond}) {{ {tmp} := {left}; }} else {{ {tmp} := {right}; }}")
                self.emit("  }")
                self.emit("}")
                self.trace.append(("if", f"isnan({left})", [("assign", tmp, right, ty)],
                                   [("if", f"isnan({right})", [("assign", tmp, left, ty)],
                                     [("if", cond, [("assign", tmp, left, ty)],
                                       [("assign", tmp, right, ty)])])]))
            else:
                self.emit(f"if ({cond}) {{ {tmp} := {left}; }} else {{ {tmp} := {right}; }}")
                self.trace.append(("if", cond, [("assign", tmp, left, ty)],
                                   [("assign", tmp, right, ty)]))
            return tmp, shape
        raise TritonError(f"不支持的函数调用 {fname}")

    # ---- 语句 ----

    def grid_vars(self, text):
        """文本里出现的网格变量（__pid0 / __lane0 之类）。"""
        return {v for v in self.grid if re.search(r"\b" + v + r"\b", text)}

    def expr_support(self, text, node):
        """一个表达式依赖哪些网格变量：文本里直接出现的，加上它引用的变量的依赖。"""
        support = self.grid_vars(text)
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                support |= self.support.get(n.id, set())
        return support

    def access_support(self, acc):
        """一次访存依赖哪些网格变量：地址、掩码、到达它的路径条件。"""
        support = self.grid_vars(acc.index) | self.grid_vars(acc.mask or "")
        for cond in acc.path:
            support |= self.grid_vars(cond)
        return support

    def assign(self, name, value):
        if self.frozen:
            return
        self.last_support = None
        if (isinstance(value, ast.Call) and _func_name(value.func) == "tl.atomic_add") \
                or any(isinstance(n, ast.Name) and n.id in self.tainted for n in ast.walk(value)):
            self.tainted.add(name)   # 原子操作的返回值及其派生值不能进规约
        if self.is_bool(value):
            text, shape = self.eval_bool(value)
            if self.frozen:   # 求值时遇到了第一次读内存：这个变量不算"读内存之前"能算出来的
                return
            self.support[name] = self.expr_support(text, value)
            if self.inline:
                self.env[name] = (text, "formula", shape)
                return
            self.declare(name)
            self.emit(f"if ({text}) {{ {name} := 1; }} else {{ {name} := 0; }}")
            self.env[name] = (name, "flag", shape)
            self.trace.append(("assign", name, text, "flag"))
            self.defs[name] = (text, "flag")
            self.inline_env[name] = (self.inline_text(value, True), shape)
            return
        text, shape = self.eval_arith(value)
        if self.frozen:
            return
        from_load = isinstance(value, ast.Call) and _func_name(value.func) == "tl.load" \
            and self.accesses and self.accesses[-1].kind == "load"
        if from_load:
            self.loads[name] = (self.accesses[-1].ptr, value.args[0],
                                self.keyword(value, "mask"), shape)
            self.support[name] = self.access_support(self.accesses[-1])
        else:
            self.loads.pop(name, None)
            if self.last_support is not None:
                self.support[name] = set(self.last_support)   # tl.max / tl.min：与被归约的 lane 无关
            else:
                self.support[name] = self.expr_support(text, value)
        ty = "f32" if self.is_float(value) else "int"
        if self.inline:
            self.env[name] = (text, ty, shape)
            return
        self.declare(name, ty)
        self.emit(f"{name} := {text};")
        self.env[name] = (name, ty, shape)
        self.trace.append(("assign", name, text, ty))
        self.defs[name] = (text, ty)
        self.inline_env[name] = (self.inline_text(value), shape)

    def inline_text(self, value, is_bool=False):
        """用内联方式再算一遍右值：变量换成定义式，读内存换成 0；不产生任何语句。"""
        self.inline_view = True
        try:
            return (self.eval_bool(value) if is_bool else self.eval_arith(value))[0]
        finally:
            self.inline_view = False

    def store(self, call):
        if self.frozen:
            return
        if len(call.args) < 2:
            raise TritonError("tl.store 需要 (指针, 值)")
        ptr, index, index_shape, offset = self.pointer_expr(call.args[0])
        value_node = call.args[1]
        value, value_shape = self.eval_arith(value_node)
        if self.dtypes.get(ptr) == "f32" and not self.is_float(value_node):
            value = self.promote(value_node)
        elif self.dtypes.get(ptr) != "f32" and self.is_float(value_node):
            raise TritonError(f"不能把浮点值写入 int 指针 {ptr}（用 dtype: {ptr} = f32 声明为浮点指针）")
        if not index_shape and value_shape:
            index_shape = value_shape   # 标量地址配 tile 值：地址广播成 tile，每个 lane 写同一个地址
        _broadcast(value_shape, index_shape)
        mask, mask_shape = self.eval_mask(self.keyword(call, "mask"), index_shape)
        if ptr in self.loop_loads:
            raise TritonError(f"循环体内读取了 {ptr}，循环外又写入 {ptr}，无法生成读写独立旁条件")
        if isinstance(value_node, ast.Name) and value_node.id in self.support:
            support = set(self.support[value_node.id])
        else:
            support = self.expr_support(value, value_node)
        acc = Access("store", ptr, index, mask, self.src_line,
                     tuple(self.path_conds), offset, frozenset(support))
        support |= self.access_support(acc)
        acc.support = frozenset(support)
        self.accesses.append(acc)
        if self.inline:
            self.inline_stores += 1
            return
        self.bounds_assert(ptr, index, mask)
        if mask is None:
            self.emit(f"{self.mem(ptr)}[{index}] := {value};")
        else:
            self.emit(f"if ({mask}) {{ {self.mem(ptr)}[{index}] := {value}; }}")

    def block_stmts(self, stmts):
        saved, saved_trace = self.stmts, self.trace
        self.stmts, self.trace = [], []
        for stmt in stmts:
            self.stmt(stmt)
        block, block_trace = self.stmts, self.trace
        self.stmts, self.trace = saved, saved_trace
        return block, block_trace

    def loop_type(self, name, body) -> str:
        """循环里赋值的变量类型：循环体里有一次赋的是 f32 就按 f32 声明。"""
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id == name and self.is_float(stmt.value):
                        return "f32"
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) \
                    and stmt.target.id == name:
                if self.is_float(stmt.value) or (name in self.env and self.env[name][1] == "f32"):
                    return "f32"
        return "int"

    def stmt(self, node):
        if self.frozen:
            return
        self.src_line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            return  # docstring
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise TritonError("只支持给单个变量赋值")
            self.assign(node.targets[0].id, node.value)
            return
        if isinstance(node, ast.AugAssign):
            if not isinstance(node.target, ast.Name):
                raise TritonError("只支持对单个变量做增量赋值")
            op = BIN_OPS.get(type(node.op))
            if op is None:
                raise TritonError(f"不支持的增量运算符 {type(node.op).__name__}")
            self.assign(node.target.id,
                        ast.BinOp(left=node.target, op=node.op, right=node.value))
            return
        if isinstance(node, ast.For):
            var, lo, hi, step = _loop_header(node)
            assigned = _assigned_names(node.body)
            if var in assigned:
                raise TritonError(f"循环变量 {var} 不能在循环体里赋值")
            if self.inline:
                # 旁条件只重放一遍循环体：循环里的读取不参与旁条件（地址随迭代变化），
                # 循环里的写入要求地址和掩码与迭代无关；循环里赋值的变量之后不能用。
                self.poisoned |= set(assigned) | {var}
                self.env[var] = (var, "int", ())   # 循环变量在内联重放里只是一个符号名
                self.loop_names.append(set(assigned) | {var})
                for inner_stmt in node.body:
                    self.stmt(inner_stmt)
                self.loop_names.pop()
                return
            hints = [text for name, text in self.invariants
                     if name == var or (name is None and self.single_loop)]
            if not hints:
                raise TritonError(f"循环 {var} 必须提供 invariant: 提示（循环不变式）")
            for name in assigned + [var]:
                if name in self.params:
                    raise TritonError(f"不能给参数 {name} 赋值")
                self.declare(name, self.loop_type(name, node.body))   # 在循环之前声明，出了循环体仍然可见
            lo_text, hi_text = self.arith(lo), self.arith(hi)
            for name in assigned + [var]:
                if re.search(r"\b" + re.escape(name) + r"\b", lo_text + " " + hi_text):
                    raise TritonError(f"range 的边界不能依赖循环里会变的量 {name}")
            self.emit(f"{var} := {lo_text};")
            self.env[var] = (var, "int", ())   # 不变式里可以引用循环变量
            self.spec_mode = True
            try:
                inv_texts = [self.boolean(_parse_expr(text)) for text in hints]
            finally:
                self.spec_mode = False
            loop_names = set(assigned) | {var}

            def mentions_loop(text):
                return bool(loop_names & set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)))

            writes_mem = any(isinstance(n, ast.Call) and _func_name(n.func) in ("tl.store", "tl.atomic_add")
                             for n in ast.walk(ast.Module(body=node.body, type_ignores=[])))
            inv_texts += self.auto_invariants(loop_names, writes_mem)
            self.emit(f"while ({var} < {hi_text})")
            for text in inv_texts:
                self.emit(f"  invariant {text};")
            self.emit("{")
            body_stmts, body_trace = self.block_stmts(node.body)
            self.stmts += body_stmts
            self.trace.append(("loop", var, hi_text, str(step), body_trace))
            self.src_line = node.lineno
            self.emit(f"  {var} := {var} + {step};")
            self.emit("}")
            return
        if isinstance(node, ast.If):
            if self.inline:
                if self.freeze_at_load:
                    # requires 只引用读内存之前定义的变量；分支里定义的变量在另一条路径上不存在
                    if any(isinstance(n, (ast.Assign, ast.AugAssign))
                           for branch in (node.body, node.orelse) for n in ast.walk(ast.Module(body=branch, type_ignores=[]))):
                        raise TritonError("requires 里不能引用定义在 if 分支里的变量")
                    return
                if not self.decisions:
                    raise TritonError("分支组合超过上限")
                decision = self.decisions.pop(0)
                self.check_poison = True
                try:
                    cond = self.boolean(node.test)
                finally:
                    self.check_poison = False
                self.path_conds.append(cond if decision else f"!({cond})")
                for stmt in (node.body if decision else node.orelse):
                    self.stmt(stmt)
                return
            cond = self.boolean(node.test)
            then_stmts, then_trace = self.block_stmts(node.body)
            else_stmts, else_trace = self.block_stmts(node.orelse)
            self.trace.append(("if", cond, then_trace, else_trace))
            self.src_line = node.lineno
            self.emit(f"if ({cond}) {{")
            self.stmts += then_stmts
            self.emit("} else {")
            self.stmts += else_stmts
            self.emit("}")
            return
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fname = _func_name(node.value.func)
            if fname == "tl.store":
                self.store(node.value)
                return
            if fname == "tl.atomic_add":
                self.eval_call(node.value)   # 返回值丢弃
                return
            raise TritonError(f"不支持的语句调用 {fname}")
        if isinstance(node, ast.Pass):
            if not self.inline:
                self.emit("skip;")
            return
        raise TritonError(f"不支持的语句 {type(node).__name__}")


def _render(stmts):
    """把 (文本, 源码行号) 列表渲染成带缩进的代码，并给出 生成行号 -> 内核源码行号 的映射。"""
    out, lines = [], {}
    for text, src in stmts:
        for piece in text.split("\n"):
            out.append("  " + piece)
            if src:
                lines[len(out)] = src
    return "\n".join(out), lines


def _all_lines(text: str, src: int) -> dict:
    # 空过程体的 VC 行号是 0，一并映射
    return {i: src for i in range(0, text.count("\n") + 2)} if src else {}


def _array_model(model, conv=int):
    """把反例里的数组模型整理成 (默认值, {下标: 值})；认不出来的返回 None。

    反例里的数组是 solver 给出的结构化字典 {"else": 默认值, "下标": 值, ...}；
    嵌套 map 等认不出来的形式是截断的文本，按未知处理。conv 把元素值换成 Python 值。
    """
    try:
        if isinstance(model, dict):
            if "else" not in model:
                return None
            entries = {int(k): conv(v) for k, v in model.items() if k != "else"}
            return conv(model["else"]), entries
        return parse_array_model(model, conv)
    except (ValueError, TypeError):
        return None


def _value(e, env: dict):
    """在反例赋值下求算术表达式的值；认不出来的 map 读取返回 None。

    int 表达式的值是 Python int；f32 表达式的值是 Fraction（有限值）、math.inf 或 NaN。
    """
    if isinstance(e, Num):
        return e.value
    if isinstance(e, FloatLit):
        try:
            return _f32(Fraction(e.text))
        except (ValueError, ZeroDivisionError):
            return None
    if isinstance(e, Var):
        v = env.get(e.name)
        return v if isinstance(v, (int, Fraction, float)) and not isinstance(v, bool) else None
    if isinstance(e, Select):
        if not isinstance(e.map, Var):
            return None
        conv = _parse_f32_text if e.map.name.startswith("memf") else int
        model = _array_model(env.get(e.map.name), conv)
        index = _value(e.index, env)
        if model is None or index is None:
            return None
        default, entries = model
        return entries.get(index, default)
    if isinstance(e, BinOp):
        a, b = _value(e.left, env), _value(e.right, env)
        if a is None or b is None:
            return None
        if isinstance(a, float) or isinstance(b, float) or isinstance(a, Fraction) or isinstance(b, Fraction):
            if e.op == "+":
                return _fadd(a, b)
            if e.op == "-":
                return _fadd(a, -b)
            if e.op == "*":
                return _fmul(a, b)
            if e.op == "/":
                return _fdiv(a, b)
            return None
        if e.op == "+":
            return a + b
        if e.op == "-":
            return a - b
        if e.op == "*":
            return a * b
        if e.op == "div":
            return a // b
        if e.op == "mod":
            return a % b
    return None


def _truth(b, env: dict):
    """三值求值：True / False / None（未知）。量词一律未知。"""
    if isinstance(b, BoolLit):
        return b.value
    if isinstance(b, Cmp):
        a, c = _value(b.left, env), _value(b.right, env)
        if a is None or c is None:
            return None
        # Python 对 NaN 的比较与 IEEE 一致：< <= > >= == 为假，!= 为真
        return {"<": a < c, "<=": a <= c, ">": a > c, ">=": a >= c,
                "==": a == c, "!=": a != c}[b.op]
    if isinstance(b, FloatPred):
        v = _value(b.expr, env)
        if v is None:
            return None
        if b.kind == "isnan":
            return _is_nan(v)
        if b.kind == "isinf":
            return _is_inf(v)
        return not _is_nan(v) and not _is_inf(v)
    if isinstance(b, BitsEq):
        a, c = _value(b.left, env), _value(b.right, env)
        if a is None or c is None:
            return None
        return a == c or (_is_nan(a) and _is_nan(c))
    if isinstance(b, Not):
        v = _truth(b.operand, env)
        return None if v is None else not v
    if isinstance(b, (And, Or, Imp)):
        left, right = _truth(b.left, env), _truth(b.right, env)
        if left is None or right is None:
            return None
        if isinstance(b, And):
            return left and right
        if isinstance(b, Or):
            return left or right
        return (not left) or right
    return None


def _eval_int(text: str, env: dict):
    try:
        return _value(BoogieParser(text).parse_aexpr(), env)
    except ParseError:
        return None


def _eval_bool(text: str, env: dict):
    try:
        return _truth(BoogieParser(text).parse_bexpr(), env)
    except ParseError:
        return None


def _failed_assert(trace, env: dict):
    """按反例把逐 lane 过程具体执行一遍（只算标量），返回第一条不成立的访存断言。

    反例里只有 VC 的自由变量，程序变量在 wp 里被代换掉了，所以要顺着轨迹重新算出来。
    数组模型取反例里的结构化值（见 _array_model），认不出来的地址算不出值，
    该断言视为未知，不定位。
    """
    assigned = set()

    def run(steps, env):
        for step in steps:
            if step[0] == "assign":
                _, name, text, kind = step
                value = _eval_bool(text, env) if kind == "flag" else _eval_int(text, env)
                env[name] = None if value is None else (int(value) if kind == "flag" else value)
                assigned.add(name)
            elif step[0] == "if":
                cond = _eval_bool(step[1], env)
                if cond is None:
                    for name in assigned:
                        env[name] = None
                else:
                    run(step[2] if cond else step[3], env)
            elif step[0] == "loop":
                _, var, hi, step_text, body = step
                count = 0
                while count < 10000 and _eval_bool(f"{var} < {hi}", env) is True:
                    found = run(body, env)
                    if found:
                        return found
                    current = env.get(var)
                    if not isinstance(current, int):
                        break
                    env[var] = current + int(step_text)
                    count += 1
            elif step[0] == "assert" and _eval_bool(step[2], env) is False:
                return step[1], step[3]
        return None

    return run(trace, dict(env))


def _rename(expr: str, suffix: str, names) -> str:
    """给内联表达式里的网格变量名加后缀，得到另一份副本。"""
    for name in names:
        expr = re.sub(r"\b" + re.escape(name) + r"\b", name + suffix, expr)
    return expr


def _tile_offset(expr: str):
    """把内联后的 tile 偏移拆成 (程序号所在轴, lane 所在轴, 块长)。

    接受 <程序号> * <常数> + <lane 下标>（两种顺序）、<程序号> + <lane 下标>（块长为 1）、
    单独的 <lane 下标>，以及没有 lane 的 <程序号> 和 <程序号> * <常数>（每个程序写一个地址）；
    程序号所在轴为 None 表示偏移里没有程序号，lane 所在轴为 None 表示偏移里没有 lane。
    不是这些形式时返回 None。
    """
    m = re.fullmatch(r"\(\(__pid(\d) \* (\d+)\) \+ __lane(\d)\)", expr)
    if m:
        return int(m.group(1)), int(m.group(3)), int(m.group(2))
    m = re.fullmatch(r"\(__lane(\d) \+ \(__pid(\d) \* (\d+)\)\)", expr)
    if m:
        return int(m.group(2)), int(m.group(1)), int(m.group(3))
    m = re.fullmatch(r"\(__pid(\d) \+ __lane(\d)\)", expr)
    if m:
        return int(m.group(1)), int(m.group(2)), 1
    m = re.fullmatch(r"__lane(\d)", expr)
    if m:
        return None, int(m.group(1)), 1
    m = re.fullmatch(r"__pid(\d)", expr)
    if m:
        return int(m.group(1)), None, 1
    m = re.fullmatch(r"\(__pid(\d) \* (\d+)\)", expr)
    if m:
        return int(m.group(1)), None, int(m.group(2))
    return None


def _substitute(expr: str, mapping: dict) -> str:
    for name, replacement in mapping.items():
        expr = re.sub(r"\b" + re.escape(name) + r"\b", replacement, expr)
    return expr


def _parse_expr(text: str):
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError as e:
        raise TritonError(f"规约表达式语法错误：{text!r}（{e.msg}）")


def translate_triton(source: str, overflow: str = None) -> TritonProgram:
    """翻译一个 Triton 源文件。单个内核时行为与以前相同；多个内核时要在模块 docstring 里用
    launch: 声明启动顺序，同一阶段里的内核并发执行，验证器检查它们的读写缓冲区互不重叠。"""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise TritonError(f"内核源码语法错误：第 {e.lineno} 行 {e.msg}")
    kernels = find_kernels(tree)
    module_spec = parse_module_spec(ast.get_docstring(tree))
    if not module_spec["launch"]:
        if len(kernels) != 1:
            raise TritonError("需要恰好一个 @triton.jit 内核；多个内核时要在文件开头的 docstring 里"
                              "用 launch: 声明启动顺序")
        return _translate_kernel(kernels[0], parse_spec(ast.get_docstring(kernels[0])), overflow)
    programs = {k.name: _translate_kernel(k, parse_spec(ast.get_docstring(k)), overflow)
                for k in kernels}
    schedule_notes = _check_schedule(programs, module_spec)
    first = next(iter(programs.values()))
    return TritonProgram(
        first.name,
        [item for prog in programs.values() for item in prog.procedures],
        [note for prog in programs.values() for note in prog.notes] + schedule_notes,
        {"module": module_spec, "kernels": {name: prog.spec for name, prog in programs.items()}},
        lines={k: v for prog in programs.values() for k, v in prog.lines.items()},
        traces={k: v for prog in programs.values() for k, v in prog.traces.items()},
        store_lines={k: v for prog in programs.values() for k, v in prog.store_lines.items()},
        overflows={k: v for prog in programs.values() for k, v in prog.overflows.items()},
    )


def _check_schedule(programs: dict, module_spec: dict) -> list:
    """并发阶段里的内核：一方写的缓冲区不能是另一方读或写的缓冲区，除非声明了不重叠。"""
    seen = set()
    for phase in module_spec["launch"]:
        for name in phase:
            if name not in programs:
                raise TritonError(f"launch: 引用了没有定义的内核 {name}")
            if name in seen:
                raise TritonError(f"launch: 内核 {name} 出现了多次")
            seen.add(name)
    missing = set(programs) - seen
    if missing:
        raise TritonError(f"launch: 没有声明这些内核的启动顺序：{', '.join(sorted(missing))}")
    for pair in module_spec["disjoint"]:
        for item in pair:
            kernel, _, ptr = item.partition(".")
            if kernel not in programs or ptr not in programs[kernel].reads | programs[kernel].writes:
                raise TritonError(f"disjoint: {item} 不是某个内核访问过的指针参数")
    declared = {frozenset(pair) for pair in module_spec["disjoint"]}
    concurrent = [phase for phase in module_spec["launch"] if len(phase) > 1]
    for phase in concurrent:
        for i, a in enumerate(phase):
            for b in phase[i + 1:]:
                conflicts = []
                for x, y in ((a, b), (b, a)):
                    for p in sorted(programs[x].writes):
                        for q in sorted(programs[y].reads | programs[y].writes):
                            if frozenset((f"{x}.{p}", f"{y}.{q}")) not in declared:
                                conflicts.append(f"{x}.{p}（{x} 写）与 {y}.{q}（{y} 读或写）")
                if conflicts:
                    raise TritonError(f"并发启动的 {a} 与 {b} 会互相干扰：{'；'.join(conflicts)}。"
                                      f"这些缓冲区没有用 disjoint: 声明不重叠")
    if concurrent:
        return [f"并发阶段 {'、'.join(' '.join(phase) for phase in concurrent)} 里的内核读写不同的缓冲区"
                f"（按 disjoint: 声明的区间不重叠）。"]
    return ["所有内核按 launch: 声明的顺序依次启动，不存在内核之间的竞争。"]


def _is_atomic_balance(text: str, ptr: str) -> bool:
    """ensures 里的每个 atomic_sum(p, e) 是否都写成 read(p, e) == old_read(p, e) + atomic_sum(p, e)。

    外面可以套 all(... for i in range(...)) 这样的有界量词。
    """
    node = _parse_expr(text)

    def call(n, name):
        return (isinstance(n, ast.Call) and _func_name(n.func) == name and len(n.args) == 2
                and isinstance(n.args[0], ast.Name) and n.args[0].id == ptr)

    balanced = set()
    for sub in ast.walk(node):
        if not (isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(sub.ops[0], ast.Eq)):
            continue
        left, right = sub.left, sub.comparators[0]
        if not (isinstance(right, ast.BinOp) and isinstance(right.op, ast.Add)):
            continue
        if call(left, "read") and call(right.left, "old_read") and call(right.right, "atomic_sum") \
                and ast.dump(right.left.args[1]) == ast.dump(left.args[1]) \
                == ast.dump(right.right.args[1]):
            balanced.add(id(right.right))
    total = sum(1 for sub in ast.walk(node)
                if isinstance(sub, ast.Call) and _func_name(sub.func) == "atomic_sum")
    return total > 0 and len(balanced) == total


def _check_atomic_functional(kernel, body, dtypes, sizes, declared, grid):
    """atomic_sum 功能规约目前只支持：只用原子加写入、没有循环、一维 grid、一个被写的 int 指针。"""
    if any(isinstance(n, ast.Call) and _func_name(n.func) == "tl.store" for n in ast.walk(kernel)):
        raise TritonError("atomic_sum 暂只支持只用 tl.atomic_add 写入的内核（没有 tl.store）")
    if any(isinstance(n, ast.For) for n in ast.walk(kernel)):
        raise TritonError("atomic_sum 暂不支持带循环的内核")
    if set(grid) != {"__pid0", "__lane0"}:
        raise TritonError("atomic_sum 暂只支持一维 grid 的内核")
    atomic = sorted({a.ptr for a in body.accesses if a.kind == "atomic"})
    if len(atomic) != 1:
        raise TritonError("atomic_sum 暂只支持恰好一个被 tl.atomic_add 写入的指针")
    ptr = atomic[0]
    if ptr not in sizes:
        raise TritonError(f"atomic_sum 需要先用 size: 声明 {ptr} 的大小")
    if dtypes.get(ptr) == "f32":
        raise TritonError("atomic_sum 暂不支持浮点指针：浮点加法不满足结合律，结果取决于执行顺序")
    for a in body.accesses:
        if a.kind == "load" and a.ptr != ptr and frozenset((a.ptr, ptr)) not in declared:
            raise TritonError(f"atomic_sum 需要用 disjoint: 声明 {a.ptr} 与 {ptr} 不重叠")
        if a.kind == "atomic" and any(re.search(r"\b" + re.escape(name) + r"\b", a.value)
                                       for name in body.tainted):
            raise TritonError("atomic_sum 暂不支持依赖前一次 tl.atomic_add 返回值的贡献："
                              "那个值取决于执行顺序")


def _atomic_procedure(name, scalars, scalar_decl, dtypes, sizes, grid, assumes, disjoint_facts,
                      requires, ensures, body_text, inl_paths, ptr):
    """顺序化的整核过程：把 (pid, lane) 按固定顺序逐个执行一遍逐 lane 的读-改-写。

    未解释函数 __asum(a, k) 是"前 k 个 lane 对地址 a 的贡献之和"：循环不变式说 mem[a] 等于旧值加上
    __asum1(a, k)，每一步用 assume 的公理把它展开一次（递归出现的位置是 __asum1，避免无限展开）。
    因为 int 加法可交换，顺序化的结果与原子操作的真实执行顺序无关。
    """
    block = grid["__lane0"]
    total = f"(n_programs0 * {block})"
    k = "__k"
    decode = {"__pid0": f"({k} div {block})", "__lane0": f"({k} mod {block})"}
    terms = []
    for path in inl_paths:
        for a in path.accesses:
            if a.kind != "atomic":
                continue
            cond = " && ".join(f"({c})" for c in list(a.path) + ([a.mask] if a.mask else [])) or "true"
            terms.append(_substitute(f"ite(({cond}) && ({a.index} == a), {a.value}, 0)", decode))
    contrib = " + ".join(terms) or "0"
    size = sizes[ptr]
    lane_requires = " && ".join(f"({text})" for text in requires)
    decl = [scalar_decl(p) for p in scalars] + ["__pid0: int", "__lane0: int", "n_programs0: int",
                                               "n_programs1: int", "mem: [int]int", "mem__old: [int]int"]
    pre = [f"0 <= __pid0 && __pid0 < n_programs0", f"0 <= __lane0 && __lane0 < {block}",
           "mem == mem__old"] + assumes + disjoint_facts
    pre.append(f"forall a: int :: __asum1(a, {total}) == __asum(a, {total})")
    frame = f"forall a: int :: a < {ptr} || {ptr} + {size} <= a ==> mem[a] == mem__old[a]"
    # 每个 lane 的前条件：第 j 个 lane 就是 (j div BLOCK, j mod BLOCK)
    lane_inv = (f"forall j: int :: 0 <= j && j < {total} ==> "
                f"({_substitute(lane_requires, {'__pid0': f'(j div {block})', '__lane0': f'(j mod {block})'})})"
                if lane_requires else None)
    if lane_inv:
        pre.append(lane_inv)
    out = ["function __asum(a: int, k: int): int;", "function __asum1(a: int, k: int): int;",
           f"procedure {name}_atomic({', '.join(decl)})"]
    out += [f"  requires {c};" for c in pre]
    out += [f"  ensures {c};" for c in ensures + [frame]]
    out.append("{")
    out.append("  assume forall a: int :: __asum1(a, 0) == 0;")
    out.append(f"  var {k}: int;")
    out.append(f"  {k} := 0;")
    out.append(f"  while ({k} < {total})")
    out.append(f"    invariant 0 <= {k} && {k} <= {total};")
    out.append(f"    invariant forall a: int :: {ptr} <= a && a < {ptr} + {size} ==>"
               f" mem[a] == mem__old[a] + __asum1(a, {k});")
    out.append(f"    invariant {frame};")
    out.append(f"    invariant forall a: int :: __asum1(a, {total}) == __asum(a, {total});")
    if lane_inv:
        out.append(f"    invariant {lane_inv};")
    for text in assumes + disjoint_facts:
        out.append(f"    invariant {text};")
    out.append("  {")
    # 展开一步的公理与桥接等式都针对当前这一轮的 __k，所以放在循环体里 assume
    out.append(f"    assume forall a: int :: 0 <= {k} && {k} < {total} ==>"
               f" __asum1(a, {k} + 1) == __asum(a, {k}) + ({contrib});")
    out.append(f"    assume forall a: int :: __asum1(a, {k}) == __asum(a, {k});")   # 桥接：展开一步
    out.append(f"    __pid0 := {k} div {block};")
    out.append(f"    __lane0 := {k} mod {block};")
    if lane_requires:
        out.append(f"    assume {_substitute(lane_requires, decode)};")   # 当前 lane 的前条件
    out.append(body_text)
    out.append(f"    {k} := {k} + 1;")
    out.append("  }")
    out.append("}")
    return "\n".join(out)


def _translate_kernel(kernel, spec: dict, overflow: str = None) -> TritonProgram:
    two_d = _uses_two_d(kernel)
    params = [a.arg for a in kernel.args.args]
    constexprs = [a.arg for a in kernel.args.args if _is_constexpr(a.annotation)]
    consts = dict(spec["const"])
    for name in constexprs:
        if name not in consts:
            raise TritonError(f"constexpr 参数 {name} 需要用 const: 给出具体值（覆盖性证明需要）")
    pointers = spec["pointers"] or [p for p in params if p.endswith("_ptr")]
    for ptr in spec["size"]:
        if ptr not in pointers:
            raise TritonError(f"size: 指向的不是指针参数 {ptr}")
    for ptr in spec["covers"]:
        if ptr not in pointers:
            raise TritonError(f"covers: 指向的不是指针参数 {ptr}")
    scalars = [p for p in params if p not in consts]
    dtypes = dict(spec["dtype"])
    for name in dtypes:
        if name not in pointers and name not in params:
            raise TritonError(f"dtype: 指向的不是指针参数或标量参数 {name}")
    floats = sorted(ptr for ptr in pointers if dtypes.get(ptr) == "f32")

    def scalar_decl(name):
        # 指针参数总是 int（地址）；dtype: 标量 = f32 声明浮点标量
        return f"{name}: f32" if name not in pointers and dtypes.get(name) == "f32" else f"{name}: int"

    # 初始环境：只有参数和常量，用来翻译 requires / assumes / size / covers
    init = Translator(pointers, consts, {}, two_d=two_d, dtypes=dtypes)
    init.setup(params)
    init.spec_mode = True
    sizes = {ptr: init.arith(_parse_expr(text)) for ptr, text in spec["size"].items()}
    disjoint_facts = []
    for a, b in spec["disjoint"]:
        for ptr in (a, b):
            if ptr not in pointers:
                raise TritonError(f"disjoint: 指向的不是指针参数 {ptr}")
        if a == b:
            raise TritonError(f"disjoint: 不能写同一个指针 {a}")
        if a not in sizes or b not in sizes:
            raise TritonError(f"disjoint: {a} 和 {b} 都需要先用 size: 声明大小")
        disjoint_facts.append(f"({a} + {sizes[a]} <= {b} || {b} + {sizes[b]} <= {a})")
    assumes = [init.boolean(_parse_expr(text)) for text in spec["assumes"]]
    # requires 可以引用内核变量（mask、offsets 等），但只能是第一次读内存之前定义的那些
    pre = Translator(pointers, consts, {}, inline=True, two_d=two_d, freeze_at_load=True,
                     dtypes=dtypes)
    pre.setup(params)
    for stmt in kernel.body:
        pre.stmt(stmt)
    requires = [pre.boolean(_parse_expr(text)) for text in spec["requires"]]
    covers = {}
    for ptr, (addr_text, cond_text) in spec["covers"].items():
        addr_node, cond_node = _parse_expr(addr_text), _parse_expr(cond_text)
        # 坐标：既不是内核参数、也不是前端引入的符号量的名字
        free = list(dict.fromkeys(n for n in _free_names(addr_node) + _free_names(cond_node)
                                  if n not in init.env and not n.startswith("__")))
        for name in free:
            init.env[name] = (name, "int", ())
        covers[ptr] = (init.arith(addr_node), init.boolean(cond_node), free)
    for name in spec["tiles"]:
        if name not in {c for entry in covers.values() for c in entry[2]}:
            raise TritonError(f"tiles: 里的坐标 {name} 没有出现在任何 covers: 行里")

    loops = [n for n in ast.walk(kernel) if isinstance(n, ast.For)]
    loop_vars = {n.target.id for n in loops if isinstance(n.target, ast.Name)}
    for name, _ in spec["invariant"]:
        if name is not None and name not in loop_vars:
            raise TritonError(f"invariant 指定的循环变量 {name} 不是任何循环的变量")
    if len(loops) > 1 and any(name is None for name, _ in spec["invariant"]):
        raise TritonError("内核有多个循环时，invariant 要写成 invariant <循环变量>: <表达式>")

    # 逐 lane 过程。先空跑一遍拿到网格变量，才能把它们的范围写进循环不变式
    probe = Translator(pointers, consts, sizes, two_d=two_d, dtypes=dtypes,
                       invariants=spec["invariant"], single_loop=len(loops) <= 1)
    probe.setup(params)
    for stmt in kernel.body:
        probe.stmt(stmt)
    grid = probe.grid
    if not any(name.startswith("__lane") for name in grid):
        raise TritonError("需要内核用 tl.arange 定义 lane 空间")

    overflow = spec["overflow"] or overflow
    if overflow is not None and overflow not in OVERFLOW_RANGES and overflow != "f32":
        raise TritonError(f"overflow: 只支持 int32 / int64 / f32，遇到 {overflow!r}")
    fresh = ["mem == mem__old"] + (["memf == memf__old"] if floats else [])
    # 只读视图：ensures 里读"没被写、且与所有被写指针声明了不重叠"的指针时，读写之前的内存
    # （f32 指针总是这样读；int 指针只在用 sum(p, a, b) 时这样读）。视图与内存相等这件事
    # 也要进循环不变式，所以先用空跑的结果把视图定下来。
    probe_written = {a.ptr for a in probe.accesses if a.kind in ("store", "atomic")}
    declared = {frozenset(pair) for pair in spec["disjoint"]}

    def viewable(p, written, sum_ptrs):
        return (p not in written and (dtypes.get(p) == "f32" or p in sum_ptrs)
                and all(frozenset((p, q)) in declared for q in written))

    def view_facts(ptrs):
        return ((["memf_r == memf"] if any(dtypes.get(p) == "f32" for p in ptrs) else [])
                + (["mem_r == mem"] if any(dtypes.get(p) != "f32" for p in ptrs) else []))

    probe_views = {p for p in pointers if viewable(p, probe_written, probe.sum_ptrs)}
    pre_texts = [f"0 <= {v} && {v} < {grid[v]}" for v in grid]
    pre_texts += fresh + view_facts(probe_views) + requires + assumes
    body = Translator(pointers, consts, sizes, two_d=two_d,
                      overflow=OVERFLOW_RANGES.get(overflow),
                      float_check=(overflow == "f32"),
                      invariants=spec["invariant"], single_loop=len(loops) <= 1,
                      preconditions=pre_texts, disjoint_facts=disjoint_facts, dtypes=dtypes)
    body.setup(params)
    for stmt in kernel.body:
        body.stmt(stmt)
    stores = [a for a in body.accesses if a.kind in ("store", "atomic")]
    atomic_ptrs = {a.ptr for a in body.accesses if a.kind == "atomic"}
    # ensures 里读"没被写、且与所有被写指针声明了不重叠"的 f32 指针时，读只读视图 memf_r
    # （它等于写之前的 memf）。直接读写后的 memf 会让 Z3 在"读-写-读"上时快时慢。
    written = {a.ptr for a in stores}
    # ensures 里用 atomic_sum(p, i) 时，功能规约放到顺序化的整核过程里证明（见 _atomic_procedure）
    functional = any("atomic_sum(" in text for text in spec["ensures"])
    if functional:
        _check_atomic_functional(kernel, body, dtypes, sizes, declared, grid)
        for text in spec["ensures"]:
            if "atomic_sum(" in text and not _is_atomic_balance(text, next(iter(atomic_ptrs))):
                raise TritonError("atomic_sum(p, i) 目前只能写成 read(p, i) == old_read(p, i)"
                                  " + atomic_sum(p, i)：它说明每个地址的最终值等于旧值加上命中它的贡献之和")
        body.atomic_ptrs = set(atomic_ptrs)
        body.atomic_total = f"(n_programs0 * {grid['__lane0']})"
    body.view_ptrs = {p for p in pointers if viewable(p, written, body.sum_ptrs)}
    float_view = any(dtypes.get(p) == "f32" for p in body.view_ptrs)
    int_view = any(dtypes.get(p) != "f32" for p in body.view_ptrs)
    for text in spec["ensures"]:
        for node in ast.walk(_parse_expr(text)):
            if isinstance(node, ast.Call) and _func_name(node.func) in ("read", "old_read") \
                    and isinstance(node.args[0], ast.Name) and node.args[0].id in atomic_ptrs \
                    and not functional:
                raise TritonError(f"指针 {node.args[0].id} 被 tl.atomic_add 写入，最终内容取决于"
                                  f"调度顺序，不能出现在 ensures 里（用 atomic_sum 给出功能规约）")
            if isinstance(node, ast.Name) and node.id in body.tainted:
                raise TritonError("tl.atomic_add 的返回值取决于调度顺序，不能出现在 ensures 里")
    body.spec_mode = True
    ensures = [body.boolean(_parse_expr(text)) for text in spec["ensures"]]
    body.spec_mode = False
    def unchanged(a):
        """被掩码屏蔽的地址没有被改过：f32 要比逐位相同（NaN 与自身 == 不成立）。"""
        now, before = f"{body.mem(a.ptr)}[{a.index}]", f"{body.old_mem(a.ptr)}[{a.index}]"
        return f"samebits({now}, {before})" if dtypes.get(a.ptr) == "f32" else f"({now} == {before})"

    frames = [f"!({a.mask}) ==> {unchanged(a)}" for a in stores if a.mask is not None]

    grid_names = list(grid)
    bound_params = ["n_programs0", "n_programs1"]   # 两个轴的启动程序数总是声明，规约里可以直接引用
    decl = [scalar_decl(p) for p in scalars] + [f"{p}: int" for p in grid_names + bound_params]
    decl += ["mem: [int]int", "mem__old: [int]int"]
    if floats:
        decl += ["memf: [int]f32", "memf__old: [int]f32"]
    if float_view:
        decl += ["memf_r: [int]f32"]
    if int_view:
        decl += ["mem_r: [int]int"]
    pre = [f"0 <= {v} && {v} < {grid[v]}" for v in grid_names]
    pre += fresh + view_facts(body.view_ptrs) + requires + assumes + disjoint_facts
    main = [f"procedure {kernel.name}_lane({', '.join(decl)})"]
    main += [f"  requires {c};" for c in pre]
    main += [f"  ensures {c};" for c in ([] if functional else ensures) + frames]
    main.append("{")
    body_text, body_lines = _render(body.stmts)
    main.append(body_text)
    main.append("}")
    # main 此时是 [过程头, 规约…, "{", 函数体, "}"]，函数体第一行的行号是 len(main) - 2
    sum_decls = "".join(SUM_DECLS[ty] for ty in sorted(body.used_sums))
    shift = sum_decls.count("\n") + 1 if sum_decls else 0
    line_maps = {f"{kernel.name}_lane": {n + len(main) - 2 + shift: src
                                         for n, src in body_lines.items()}}
    procedures = [(f"{kernel.name}_lane", sum_decls + "\n".join(main))]

    # 旁条件：按分支组合逐条路径在内联模式下重放，拿到只含参数和网格变量的地址表达式
    inl_paths = []
    for decisions in _path_decisions(kernel.body):
        path = Translator(pointers, consts, sizes, inline=True, two_d=two_d, decisions=decisions,
                          dtypes=dtypes)
        path.setup(params)
        for stmt in kernel.body:
            path.stmt(stmt)
        path_stores = [a for a in path.accesses if a.kind == "store"]
        if len({a.ptr for a in path_stores}) != len(path_stores):
            raise TritonError("要求每条路径上每个指针参数最多写一次（tl.atomic_add 不受限）")
        inl_paths.append(path)
    inl = inl_paths[0]
    if functional:
        atomic_name = f"{kernel.name}_atomic"
        atomic_line = next(a.line for a in body.accesses if a.kind == "atomic")
        atomic_text = _atomic_procedure(kernel.name, scalars, scalar_decl, dtypes, sizes, grid,
                                        assumes, disjoint_facts, requires, ensures, body_text,
                                        inl_paths, atomic_ptrs.pop())
        procedures.append((atomic_name, atomic_text))
        line_maps[atomic_name] = _all_lines(atomic_text, atomic_line)
    # 旁条件的前提：内核自己的假设，加上 disjoint: 声明的区间不重叠。
    # 内存图只在地址依赖读入的数据、或前条件提到内存时才需要声明。
    texts = [text for path in inl_paths for a in path.accesses
             for text in (a.index, a.mask or "") + tuple(a.path)] + requires
    needs_mem = any(re.search(r"\bmemf?(__old)?\b", text) for text in texts)
    side_scalars = ", ".join([scalar_decl(p) for p in scalars + bound_params]
                             + (["mem: [int]int", "mem__old: [int]int"] if needs_mem else [])
                             + (["memf: [int]f32", "memf__old: [int]f32"]
                                if needs_mem and floats else []))
    side_hyps = (fresh if needs_mem else []) + assumes + disjoint_facts

    def ranges(suffix):
        return " && ".join(f"0 <= {v}{suffix} && {v}{suffix} < {grid[v]}" for v in grid_names)

    copies = [f"{v}_1: int" for v in grid_names] + [f"{v}_2: int" for v in grid_names]
    differ = " || ".join(f"{v}_1 != {v}_2" for v in grid_names)

    def differ_for(*accesses):
        """写-写冲突只可能发生在两次写入依赖的网格变量不同的那些 (pid, lane) 之间。

        一次写入的地址、掩码和值都与某些 lane 无关时（比如按行归约后写回一行），这些 lane
        写的是同一个地址、同一个值，不算冲突；所以只对相关的变量要求"不同的元组写不同的地址"。
        """
        used = set()
        for a in accesses:
            used |= set(a.support) if a.support is not None else set(grid_names)
        return " || ".join(f"{v}_1 != {v}_2" for v in grid_names if v in used) or "false"
    exists = ", ".join(f"{v}: int" for v in grid_names)
    # 原子操作既是写也是读：放进两个列表，冲突检查时两个都是原子就跳过
    inl_stores = [a for path in inl_paths for a in path.accesses if a.kind in ("store", "atomic")]
    inl_loads = [a for path in inl_paths for a in path.accesses if a.kind in ("load", "atomic")]

    def lane_facts(suffix):
        """内核的前条件是对每个 (pid, lane) 说的：落在范围内就成立。"""
        return [f"({ranges(suffix)}) ==> ({_rename(r, suffix, grid_names)})" for r in requires]

    def guard(a, suffix):
        """这次写入/读取实际发生的条件：路径条件 && 掩码 && 落在声明的缓冲区范围内。"""
        parts = list(a.path) + ([a.mask] if a.mask else [])
        size = sizes.get(a.ptr)
        if size is not None:
            parts.append(f"0 <= {a.index} - {a.ptr} && {a.index} - {a.ptr} < {size}")
        text = " && ".join(f"({part})" for part in parts) if parts else "true"
        return _rename(text, suffix, grid_names)

    # 不重叠：任意两次写入之间（不同路径、不同指针也算），只要来自不同的 (pid, lane)
    for k, a in enumerate(inl_stores, 1):
        for k2, b in enumerate(inl_stores, 1):
            if a.kind == "atomic" and b.kind == "atomic":
                continue   # 原子操作之间允许命中同一个地址
            name = f"{kernel.name}_disjoint_{k}" if k == k2 else f"{kernel.name}_disjoint_{k}_{k2}"
            lines = [f"procedure {name}({side_scalars}, {', '.join(copies)})",
                     f"  requires {ranges('_1')};", f"  requires {ranges('_2')};"]
            lines += [f"  requires {c};" for c in side_hyps + lane_facts("_1") + lane_facts("_2")]
            lines.append(f"  ensures (({differ_for(a, b)}) && ({guard(a, '_1')}) && ({guard(b, '_2')}))"
                         f" ==> ({_rename(a.index, '_1', grid_names)} != {_rename(b.index, '_2', grid_names)});")
            lines.append("{ }")
            procedures.append((name, "\n".join(lines)))
            line_maps[name] = _all_lines("\n".join(lines), a.line)

    # 覆盖性：按指针合并各条路径上的写入——地址空间里的每个地址至少被其中一次写入覆盖
    groups = {}
    for k, a in enumerate(inl_stores, 1):
        groups.setdefault(a.ptr, []).append((k, a))
    for ptr, group in groups.items():
        k0, first = group[0]
        name = f"{kernel.name}_cover_{k0}"
        if ptr in covers:
            addr, cond, free = covers[ptr]
            hints = {coord: ("expr", spec["tiles"][coord]) if coord in spec["tiles"] else None
                     for coord in free}
            missing = [coord for coord, hint in hints.items() if hint is None]
            if missing:
                raise TritonError(f"covers: 的坐标 {', '.join(missing)} 需要在 tiles: 里"
                                  f"说明它由哪条轴的 tile 铺满")
        else:
            size = sizes.get(ptr)
            if size is None:
                continue
            if all(a.kind == "atomic" for _, a in group):
                continue   # 散射：不是每个地址都保证被写到
            if two_d:
                raise TritonError(f"二维内核需要用 covers: 和 tiles: 声明 {ptr} 的输出地址空间")
            addr, cond, free = "i", f"0 <= i && i < {size}", ["i"]
            # 偏移形如 程序号 * 块长 + lane 时自动取见证，不需要存在量词
            tiles = [_tile_offset(a.offset) for _, a in group]
            canonical = all(t is not None and t == tiles[0] and t[1] == 0 for t in tiles)
            hints = {"i": ("tile", tiles[0]) if canonical else None}
        extra = "".join(f", {n}: int" for n in free)
        head = f"procedure {name}({side_scalars}{extra})"
        req = [f"  requires {cond};"]
        if all(hint is not None for hint in hints.values()):
            # 显式见证：坐标 c 落在 pid * A + lane 形式的 tile 偏移上时，取
            # pid = min(c div A, 程序数 - 1)、lane = c - pid * A。这个取法在
            # "存在某个 (pid, lane) 写到 c" 成立时一定能取到，所以断言失败就是真的没覆盖到。
            witness = {}
            decls, setup = [], []
            for coord in free:
                kind, hint = hints[coord]
                tile = hint if kind == "tile" else _tile_offset(inl.arith(_parse_expr(hint)))
                if tile is None:
                    raise TritonError(f"tiles: 的表达式 {hint!r} 必须是"
                                      f" <程序号> * <常数> + <lane 下标> 的形式")
                pid_axis, lane_axis, block = tile
                if pid_axis is None:
                    parts = {f"__lane{lane_axis}": coord}
                elif lane_axis is None:
                    pvar = f"__wp{pid_axis}"
                    bound = grid[f"__pid{pid_axis}"]
                    decls += [f"  var {pvar}: int;"]
                    setup += [f"  if ({coord} < {bound} * {block}) {{ {pvar} := {coord} div {block}; }}"
                              f" else {{ {pvar} := {bound} - 1; }}"]
                    parts = {f"__pid{pid_axis}": pvar}
                else:
                    pvar, lvar = f"__wp{pid_axis}", f"__wl{lane_axis}"
                    bound = grid[f"__pid{pid_axis}"]
                    decls += [f"  var {pvar}: int;", f"  var {lvar}: int;"]
                    setup += [f"  if ({coord} < {bound} * {block}) {{ {pvar} := {coord} div {block}; }}"
                              f" else {{ {pvar} := {bound} - 1; }}",
                              f"  {lvar} := {coord} - {pvar} * {block};"]
                    parts = {f"__pid{pid_axis}": pvar, f"__lane{lane_axis}": lvar}
                for var, replacement in parts.items():
                    if var in witness:
                        raise TritonError(f"tiles: 里 {var} 被两个不同的坐标共用，"
                                          f"tile 划分与 covers: 声明的地址空间对不上")
                    witness[var] = replacement
            used = [v for v in grid_names
                    if any(re.search(r"\b" + v + r"\b", a.index + " " + guard(a, "")) for _, a in group)]
            if any(v not in witness for v in used):
                raise TritonError(f"tiles: 没有覆盖 {ptr} 地址里用到的全部轴")
            goals = " || ".join(f"(({_substitute(guard(a, ''), witness)})"
                                f" && {_substitute(f'{a.index} == {ptr} + ({addr})', witness)})"
                                for _, a in group)
            w_ranges = " && ".join(f"0 <= {witness[v]} && {witness[v]} < {grid[v]}" for v in used)
            inside = " && ".join([w_ranges, f"({goals})"])
            w_facts = [f"({w_ranges}) ==> ({_substitute(r, witness)})" for r in requires]
            lines = [head] + req + [f"  requires {c};" for c in side_hyps + w_facts]
            lines += ["{"] + decls + setup + [f"  assert {inside};", "}"]
        else:
            # 存在量词形式：内核的前条件对范围内每个 (pid, lane) 都成立，并进量词里
            facts = " && ".join(f"({r})" for r in requires) or "true"
            goals = " || ".join(f"(({guard(a, '')}) && {a.index} == {ptr} + ({addr}))" for _, a in group)
            lines = [head] + req + [f"  requires {c};" for c in side_hyps]
            lines.append(f"  ensures exists {exists} :: ({ranges('')} && ({facts}) && ({goals}));")
            lines.append("{ }")
        procedures.append((name, "\n".join(lines)))
        line_maps[name] = _all_lines("\n".join(lines), first.line)

    # 读写独立：其他 lane（可能走另一条路径、写到另一个指针）的写入不能命中本 lane 的读取
    for li, l in enumerate(inl_loads, 1):
        for k, a in enumerate(inl_stores, 1):
            if l.kind == "atomic" and a.kind == "atomic":
                continue
            name = f"{kernel.name}_indep_{li}_{k}"
            lines = [f"procedure {name}({side_scalars}, {', '.join(copies)})",
                     f"  requires {ranges('_1')};", f"  requires {ranges('_2')};"]
            lines += [f"  requires {c};" for c in side_hyps + lane_facts("_1") + lane_facts("_2")]
            lines.append(f"  ensures (({differ}) && ({guard(l, '_1')}) && ({guard(a, '_2')}))"
                         f" ==> ({_rename(l.index, '_1', grid_names)} != {_rename(a.index, '_2', grid_names)});")
            lines.append("{ }")
            procedures.append((name, "\n".join(lines)))
            line_maps[name] = _all_lines("\n".join(lines), l.line)

    blocks = [grid[v] for v in grid_names if v.startswith("__lane")]
    pairs = {frozenset((a.ptr, b.ptr)) for a in inl_stores for b in inl_loads + inl_stores
             if a.ptr != b.ptr}
    if pairs:
        listed = "、".join(f"{a} 与 {b}" for a, b in spec["disjoint"]) or "无"
        notes = [f"disjoint: 声明的指针对（{listed}）区间不重叠，这是人给的前提；其余指针对按可能重叠"
                 f"处理，跨指针的读写独立与写写不重叠由旁条件证明。"]
    else:
        notes = ["只访问了一个指针，不涉及指针之间的重叠。"]
    notes.append(f"块大小取具体值 {', '.join(blocks)}；覆盖性是在这些块大小下证明的。")
    for a in inl_stores:
        if a.kind == "store" and a.support is not None and a.support < set(grid_names):
            free = "、".join(v for v in grid_names if v not in a.support)
            notes.append(f"写入 {a.ptr} 的地址和值都与 {free} 无关：这些 lane 写同一个地址、同一个值，"
                         f"按良性冗余写入处理，不要求它们的地址互不相同。")
    if two_d:
        notes.append("二维内核的步长用 const: 固定；符号步长下不重叠与覆盖性是非线性约束，"
                     "SMT 求解器无法判定。")
    if functional:
        notes.append("atomic_sum(p, i) 表示内核里所有命中 p + i 的 tl.atomic_add 的贡献之和。功能规约按顺序化验证："
                     "把 (pid, lane) 按固定顺序逐个执行一遍读-改-写，证明每个地址的最终值等于旧值"
                     "加上这些贡献之和、没有改到别处（int 加法可交换，与实际执行顺序无关）；"
                     "贡献的地址和值取自内核的原子加语句，规约本身不对它们另提要求；"
                     "原子操作的返回值仍不在验证范围内。")
    elif any(a.kind == "atomic" for a in inl_stores):
        notes.append("tl.atomic_add 只验证内存安全：越界，以及与非原子读写之间没有冲突；"
                     "原子写入的指针的最终内容与原子操作的返回值不在验证范围内。")
    if overflow == "f32":
        notes.append("溢出检查按 f32 进行：每个浮点运算的结果都必须是有限值"
                     "（不能溢出成无穷，也不能是 NaN）。")
    elif overflow:
        notes.append(f"溢出检查按 {overflow} 范围进行：每个算术运算的结果都必须在范围内，"
                     f"保证机器上的回绕值与这里的数学整数一致。")
    if floats:
        notes.append("f32 指针按 IEEE 754 单精度建模：+ - * / 就近舍入，比较遇 NaN 为假；"
                     "tl.maximum / tl.minimum 按 maxNum / minNum（只有一个操作数是 NaN 时返回另一个）。")
    if body.used_sums:
        notes.append("sum(p, a, b) 表示 p[a] + … + p[b-1]，按 lane 从小到大依次相加；"
                     "tl.sum 的输入 tile 在地址里必须步长为 1，只支持 int 指针。")
    notes.append("Triton 编译器与本前端的语义模型之间是独立信任边界：这里验证的是模型，不是编译后的 PTX。")
    for ptr in pointers:
        if ptr not in sizes:
            notes.append(f"指针 {ptr} 没有声明 size:，其访存越界检查被跳过。")
    lane = f"{kernel.name}_lane"
    store_line = stores[0].line if stores else 0
    return TritonProgram(kernel.name, procedures, notes, spec, lines=line_maps, trace=body.trace,
                         store_line=store_line, overflow=overflow,
                         reads={a.ptr for a in body.accesses if a.kind in ("load", "atomic")},
                         writes={a.ptr for a in body.accesses if a.kind in ("store", "atomic")},
                         traces={lane: body.trace}, store_lines={lane: store_line},
                         overflows={lane: overflow})


def verify_triton(source: str, timeout_ms: int = 10000, lock: str = None,
                  overflow=False):
    """翻译并验证一个 Triton 内核，返回 (合并后的 Report, TritonProgram)。

    lock 给出时先核对规约 hash，不一致直接抛 SpecLockError。
    overflow=True 时强制打开 int32 溢出检查；也可以给 "int32" / "int64" / "f32"。
    内核 docstring 里写了 overflow: 也会打开。
    """
    if overflow is True:
        overflow = "int32"
    program = translate_triton(source, overflow=overflow or None)
    spec_version = triton_spec_hash(program.spec)
    if lock is not None and lock != spec_version:
        raise SpecLockError(f"规约已被修改：lock 记录 {lock}，当前 {spec_version}")
    results = []
    for name, bpl in program.procedures:
        report = verify_source(bpl, timeout_ms)
        mapping = program.lines.get(name, {})
        for r in report.results:
            # 行号换回内核源码；逐 lane 过程失败时再定位到具体是哪条访存断言不成立
            kind, desc = r.vc.kind, f"[{name}] {r.vc.description}"
            line = mapping.get(r.vc.line, 0)
            if name.endswith("_lane") and r.status == "invalid":
                line = program.store_lines.get(name, 0)
                failed = _failed_assert(program.traces.get(name, []), r.counterexample)
                if failed:
                    label, src = failed
                    if label == "浮点溢出":
                        kind = "overflow"
                        desc = f"[{name}] 浮点运算结果不是有限值（溢出成无穷或产生 NaN）"
                    elif label == "溢出":
                        kind = "overflow"
                        desc = (f"[{name}] {program.overflows.get(name)} 溢出："
                                f"算术结果可能超出机器整数范围")
                    else:
                        kind = "assert"
                        desc = f"[{name}] 访存越界：{label} 的下标不在 size 声明的范围内"
                    line = src
            r.vc = VC(kind, desc, r.vc.formula, line)
            results.append(r)
    return Report(results, spec_version, source_hash(source),
                  spec_locked=lock is not None,
                  spec_matches_lock=True if lock is not None else None), program
