"""Translator：把内核体翻译成 Boogie++ 语句。inline=True 时不产生语句，只记录展开后的表达式。"""

import ast
import re
from .builtins import Builtins
from .expressions import Expressions
from .model import TritonError
from .statements import Statements


class Translator(Expressions, Builtins, Statements):
    """把内核体翻译成 Boogie++ 语句。

    每个 tile 值都表示成"第 (lane0, lane1) 个元素"的标量表达式，同时记下形状，用来检查广播是否合法。
    同一个类有三种用法，方法的行为随模式不同，读代码时要先看当前是哪种：

    - 逐 lane 翻译（默认）：产生 Boogie++ 语句和执行轨迹，断言与溢出检查在这里发出；
    - 内联重放（inline=True）：按 decisions 走分支，不产生语句；变量换成定义式，读内存换成
      mem[地址]（写过之后换成 0）。旁条件用它收集只含参数和网格变量的地址表达式；
      freeze_at_load=True 时只重放到第一次读内存为止（翻译 requires 用）；
    - 内联求值（inline_view=True）：临时把一段表达式再算一遍，变量换成 inline_env 里的定义式，
      读内存换成 0；不产生语句，用完就恢复。

    方法按职责分在三个 mixin 里：expressions（类型与表达式）、builtins（函数调用与归约）、
    statements（赋值、写入、循环、分支）。
    """

    def __init__(self, pointers, consts, sizes, inline=False, two_d=False,
                 freeze_at_load=False, decisions=None, overflow=None,
                 invariants=None, single_loop=True, preconditions=None,
                 disjoint_facts=None, dtypes=None, float_check=False):
        # ---- 配置：内核的参数、规约行与检查开关 ----
        self.pointers = pointers
        self.consts = consts
        self.sizes = sizes
        self.dtypes = dict(dtypes or {})       # 指针参数名 -> "f32"（缺省是 int）
        self.two_d = two_d
        self.overflow = overflow               # (下界, 上界)：算术结果必须落在机器整数的范围内
        self.float_check = float_check         # 浮点运算的结果必须是有限值
        self.invariants = list(invariants or [])           # [(循环变量或 None, 表达式文本)]
        self.single_loop = single_loop
        self.preconditions = list(preconditions or [])     # 逐 lane 过程的前条件文本
        self.disjoint_facts = list(disjoint_facts or [])   # disjoint: 声明的区间不重叠
        # ---- 模式 ----
        self.inline = inline                   # 内联重放：不产生语句，只记录展开后的表达式
        self.inline_view = False               # 临时用内联方式再算一遍表达式
        self.spec_mode = False                 # 正在翻译规约或不变式：不允许产生临时变量
        self.freeze_at_load = freeze_at_load   # 内联重放到第一次 tl.load / tl.where 为止
        self.frozen = False
        self.check_poison = False              # 正在算地址、掩码或分支条件
        self.relaxed = False                   # 循环里的读取：地址可以随迭代变化，不检查
        # ---- 逐 lane 翻译的状态 ----
        self.stmts = []       # (Boogie++ 文本, 内核源码行号)
        self.src_line = 0     # 当前正在翻译的内核语句的行号
        self.trace = []       # 执行轨迹：("assign", 变量, 表达式, 类型) / ("assert", 指针, 条件, 行号)
                              #             / ("if", 条件, then 轨迹, else 轨迹) / ("loop", …)
        self.env = {}         # Python 名字 -> (Boogie++ 文本, 'int' | 'f32' | 'flag' | 'formula', 形状)
        self.inline_env = {}  # 变量名 -> (内联文本, 形状)
        self.declared = set()
        self.temp = 0
        self.params = set()
        self.defs = {}        # 变量名 -> (定义它的表达式, 类型)，循环入口处成立
        self.loads = {}       # 变量名 -> (指针, 地址表达式节点, 掩码节点, 形状)：直接来自 tl.load 的变量
        self.tainted = set()  # 原子操作的返回值：取决于调度顺序，不能进规约
        self.loop_loads = set()   # 循环体里读取过的指针
        self.grid = {}        # 网格变量名 -> 上界文本（__pid{k} / __lane{k}）
        self.accesses = []    # 访存记录
        self.atomic_stmts = set()   # tl.atomic_add 的读-改-写语句在 stmts 里的下标（重放时不可被打断）
        # ---- 内联重放的状态 ----
        self.decisions = list(decisions or [])   # 依次遇到 if 取哪个分支（True / False）
        self.path_conds = []                     # 到达当前语句要经过的分支条件
        self.inline_stores = 0                   # 已经遇到几次写入
        self.poisoned = set()                    # 跳过的循环里赋值的变量：之后不能用在地址或掩码里
        self.loop_names = []                     # 所处的循环：循环变量与循环里赋值的变量
        # ---- 写-写不重叠要用的依赖集合 ----
        self.support = {}          # 变量名 -> 它的值依赖哪些 (pid, lane) 变量
        self.last_support = None   # 刚算完的右值的依赖集合（归约会显式给出）
        # ---- 规约里用到的只读视图、求和函数与原子加 ----
        self.view_ptrs = set()     # ensures 里通过只读视图 mem_r / memf_r 读取的指针
        self.used_sums = set()     # 用到的求和函数："int"
        self.sum_ptrs = set()      # tl.sum 的输入指针与规约里 sum(p, a, b) 的指针
        self.bridges = []          # tl.sum 循环体里 assume 的桥接等式（只用于说明）
        self.atomic_ptrs = set()   # 被 tl.atomic_add 写入的指针
        self.atomic_total = ""     # 原子加的总 lane 数：n_programs0 * BLOCK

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

    def zero(self, ty: str) -> str:
        return "0.0" if ty == "f32" else "0"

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

    def inline_text(self, value, is_bool=False):
        """用内联方式再算一遍右值：变量换成定义式，读内存换成 0；不产生任何语句。"""
        self.inline_view = True
        try:
            return (self.eval_bool(value) if is_bool else self.eval_arith(value))[0]
        finally:
            self.inline_view = False
