"""Translator：把内核体翻译成 Boogie++ 语句。inline=True 时不产生语句，只记录展开后的表达式。"""

import ast
import re
from .builtins import Builtins
from .expressions import Expressions
from .model import TritonError
from .statements import Statements
from .syntax import _parse_expr, _substitute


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
                 disjoint_facts=None, dtypes=None, float_check=False,
                 segmented=False, barrier_specs=None, barrier_ids=None, locks=(),
                 rank=None, peers=None, symmetric=()):
        # ---- 配置：内核的参数、规约行与检查开关 ----
        self.pointers = pointers
        self.consts = consts
        self.sizes = sizes
        self.dtypes = dict(dtypes or {})       # 指针参数名 -> "f32"（缺省是 int）
        self.two_d = two_d
        self.arange_axis = 0               # 裸 tl.arange 按哪一维取值（补维表达式里会临时改）
        self.overflow = overflow               # (下界, 上界)：算术结果必须落在机器整数的范围内
        self.float_check = float_check         # 浮点运算的结果必须是有限值
        self.invariants = list(invariants or [])           # [(循环变量或 None, 表达式文本)]
        self.single_loop = single_loop
        self.preconditions = list(preconditions or [])     # 逐 lane 过程的前条件文本
        self.disjoint_facts = list(disjoint_facts or [])   # disjoint: 声明的区间不重叠
        self.segmented = segmented             # 内核里有 tl.debug_barrier：各段用各自的内存图 mem0 / mem1 …
        self.barrier_specs = barrier_specs     # barrier: 行（每个 barrier 一行）；None 表示不翻译不变式
        self.barrier_ids = barrier_ids or {}   # id(tl.debug_barrier() 调用节点) -> 第几个 barrier
        self.locks = set(locks or ())          # locks: 声明的锁指针
        self.lock_depth = 0                    # 当前是否持有锁（0 / 1）
        self.lock_nested = 0                   # 获取锁时所处的分支层数
        self.lock_invariant = ""               # lock_invariant: 行翻译成的 Boogie++ 文本（内存图名是 mem / memf）
        self.lock_protected = set()            # lock_invariant: 里读到的指针：只能在临界区里访问
        self.lock_mem = {}                     # 持锁期间：受保护的指针 -> 它专用的内存图
        self.lock_invariant_now = ""           # 当前这次持锁用的不变式文本（内存图名换成专用的那张）
        self.lock_count = 0                    # 已经获取过几次锁（每次换一张新的内存图）
        self.rank = rank                       # P2P：本实例是哪个 rank（编译期常量）；None 表示没有 P2P
        self.peers = peers                     # P2P：rank 的总数
        self.symmetric = set(symmetric or ())  # symmetric: 声明的对称缓冲区
        self._inv_peers = {}                   # 翻译不变式时 id(read 调用) -> 读的是哪个 rank 的内存
        self._inv_entry = set()                # 翻译不变式时这些 id(read 调用) 读入口时的内存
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
        self.waits = []       # 自旋等待记录（Wait）
        self.wait_positions = {}   # id(等待) -> 逐 lane 过程里它之后的位置（release: 的前提插在这里）
        self.store_states = {}     # id(写入) -> 写入处的局部变量快照（release: 不变式用）
        self.store_positions = {}  # id(写入) -> 逐 lane 过程里写入语句的位置
        self.store_paths = {}      # id(写入) -> 这条路径上它之前的写入
        self.flag_ptrs = set()   # 被自旋等待读过的指针：标志指针，只用于等待与置位
        # ---- barrier 分段 ----
        self.seg = 0                           # 当前是第几段
        self.nested = 0                        # 所处的分支 / 循环层数（barrier 只能在内核体顶层）
        self.barrier_lines = {}                # 第几个 barrier -> 内核源码行号
        self.barrier_states = {}               # 第几个 barrier -> 局部变量快照（抬升不变式时用）
        self.barrier_positions = {}            # 第几个 barrier -> 它之后在 stmts 里的下标（下一段的前提插在这里）
        self.barrier_segs = {}                 # 第几个 barrier -> 它之前的内存图下标
        self.barrier_stores = {}               # 第几个 barrier -> 到达它之前本 lane 的写入
        self.barrier_guards = {}               # 第几个 barrier -> 包着它的分支条件
        self.path_barriers = []                # 内联重放：这条路径依次经过哪几个 barrier
        self.branch_conds = []                 # 所处的 if 的条件文本
        self.loop_bounds = []                  # 所处的循环的 (下界, 上界) 文本
        self.loop_vars = []                    # 所处的循环的循环变量
        self.top_stores = set()                # 在内核体顶层执行的写入（id）
        self.path_stores = []                  # 当前路径上、到当前位置为止的写入
        self.nonuniform = set()                # 赋值结果与 lane 有关（或依赖读进来的值）的局部变量
        self.framed = set()                    # 已经发出过 frame 断言的写入（id）
        self.base = 0                          # 外层语句块已有的语句数（块内语句在整段代码里的位置）
        self.max_seg = 0                       # 用到过的最大的内存图下标
        self.locals = set()                    # 逐 lane 过程里的局部变量：声明过的名字与临时变量
        self.assigned = {}                     # 局部变量名 -> 赋值次数
        self.inv_defs = {}                     # 能进 barrier: 不变式的局部变量 -> (定义式, 类型, 形状)
        self.inv_bad = set()                   # 其余局部变量：赋值多次、在分支 / 循环里赋值，或定义式里有内存
        self.inv_mode = False                  # 正在翻译 barrier: 不变式
        self._inv_defs = {}                    # 这次翻译用的定义式（某个 barrier 处的快照）
        self._inv_offsets = {}                 # id(read 调用节点) -> 偏移文本（抬升时把某次 read 换成指定地址）
        self._inv_loop_vars = set()            # 这个 barrier 所在循环的循环变量（可以在不变式里引用）
        self.inv_views = True                  # 不变式里 read() 对只读指针用不用视图
        self.atomic_stmts = set()   # 原子操作的读-改-写语句在 stmts 里的下标（重放时不可被打断）
        self.atomic_reads = []      # 原子操作返回的旧值：[(变量, 内存图, 地址文本)]（验证时 havoc，重放时读内存）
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
        self.used_math = set()     # 用到的数学函数（tl.exp 之类）：名字
        self.used_dots = {}        # tl.dot 的未解释函数：函数名 -> "int" | "f32"
        self.dot_tf32 = False      # 有 tl.dot 没关掉 TF32（allow_tf32 默认是 True）
        self.used_tile_fns = {}    # tl.cumsum / tl.sort / tl.flip 的未解释函数：函数名 -> (类型, 维数)
        self.tile_fn_count = 0
        self.dot_count = 0
        self.load_segs = {}        # 直接来自 tl.load 的变量 -> 读取发生在第几段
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
                     "n_programs0", "n_programs1", "n_ranks"):
            self.env.setdefault(name, (name, "int", ()))

    def emit(self, line):
        if self.spec_mode:
            raise TritonError("规约里不能出现会产生临时变量的调用（如 tl.load / tl.where）")
        self.stmts.append((line, self.src_line))

    def fresh(self):
        self.temp += 1
        name = f"__t{self.temp}"
        self.locals.add(name)
        return name

    def _base(self, ptr):
        """同一种元素类型的指针共用一张内存图：地址是绝对地址，指针之间是否重叠由地址决定。"""
        return "memf" if self.dtypes.get(ptr) == "f32" else "mem"

    def mem(self, ptr):
        """当前段的内存图：内核里有 barrier 时各段各用一张（mem0 / mem1 …），否则就是 mem。

        持锁期间，受保护的指针用 lock_invariant: 专用的内存图（见 lock_enter）。
        """
        if ptr in self.lock_mem:
            return self.lock_mem[ptr]
        base = self._base(ptr)
        return f"{base}{self.seg}" if self.segmented else base

    def lock_enter(self):
        """获取锁之后：受保护的数据换成任意满足不变式的状态，并假设不变式。

        别的 lane 在持锁期间改过这些数据，逐 lane 过程里看不到它们的写入。用一张新的内存图
        表示"任意满足不变式的状态"，临界区里对受保护指针的读写都落在它上面；这样每个临界区
        都是从任意满足不变式的状态出发验证的，而不是从入口时的内存出发。
        """
        suffix = "" if self.lock_count == 0 else str(self.lock_count)
        self.lock_count += 1
        maps = {ptr: f"__lock{'memf' if self.dtypes.get(ptr) == 'f32' else 'mem'}{suffix}"
                for ptr in sorted(self.lock_protected)}
        self.lock_mem = maps
        for name in sorted(set(maps.values())):
            self.emit(f"var {name}: [int]{'f32' if 'memf' in name else 'int'};")
        if self.lock_invariant:
            text = re.sub(r"\bmemf\b", f"__lockmemf{suffix}", self.lock_invariant)
            self.lock_invariant_now = re.sub(r"\bmem\b", f"__lockmem{suffix}", text)
            self.emit(f"assume {self.lock_invariant_now};")

    def lock_leave(self):
        """释放锁之前：断言不变式（下一个持锁者才能假设它）。"""
        if self.lock_invariant:
            self.emit(f"assert {self.lock_invariant_now};")
            self.trace.append(("assert", "锁不变式", self.lock_invariant_now, self.src_line))
        self.lock_mem = {}

    def old_mem(self, ptr):
        """当前段开始时的内存（frame 条件用）。"""
        base = self._base(ptr)
        return f"{base}{self.seg}__old" if self.segmented else f"{base}__old"

    def entry_mem(self, ptr):
        """内核入口时的内存（old_read 用）。"""
        base = self._base(ptr)
        return f"{base}__entry" if self.segmented else f"{base}__old"

    def declare(self, name, ty="int"):
        if name not in self.declared:
            self.declared.add(name)
            self.locals.add(name)
            self.emit(f"var {name}: {ty};")

    def loop_preconditions(self):
        """循环不变式里自动补的前条件。

        分段的内核里，第 k 段的循环不能沿用入口时的内存事实：前条件里提到内存的（mem0 …）
        只有第 0 段能用；当前段在循环之前还没写过内存时，补上"本段的内存图与本段开始时相同"。
        """
        if not self.segmented:
            return self.preconditions
        texts = [t for t in self.preconditions if not re.search(r"\bmemf?\d*\b", t)] if self.seg \
            else list(self.preconditions)
        if not any(a.seg == self.seg and a.kind in ("store", "atomic") for a in self.accesses):
            for base in ("mem", "memf"):
                if base == "memf" and not any(self.dtypes.get(p) == "f32" for p in self.pointers):
                    continue
                texts.append(f"{base}{self.seg} == {base}{self.seg}__old")
        return texts

    @staticmethod
    def identifiers(text) -> set:
        return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))

    def uniform(self, text: str, lanes: bool = False) -> bool:
        """表达式在同一个程序的所有 lane 上是不是同一个值：不依赖 lane 下标，也不依赖读进来的值。

        分支或循环里的 barrier 靠这一点：同一个程序的所有 lane 走过的 barrier 序列相同。
        lanes=True 时允许依赖 lane 下标（自旋等待可以写在与 lane 有关的分支里：哪个 lane 等
        哪个标志由死锁检查逐个 lane 核对）。
        """
        names = self.identifiers(text)
        seen = set()
        while names:
            name = names.pop()
            if name in seen:
                continue
            seen.add(name)
            if name.startswith("__lane"):
                if lanes:
                    continue
                return False
            if name in self.loop_vars or name in ("true", "false"):
                continue
            if name in self.params or name in self.consts or name in self.grid \
                    or name.startswith("__pid") or name.startswith("n_programs"):
                continue
            if name in self.nonuniform and not lanes:
                return False   # lanes=True 时不查这个集合：它也装着只依赖 lane 下标的名字
            entry = self.env.get(name) if self.inline else self.defs.get(name)
            if entry is None or not isinstance(entry[0], str):
                return False
            if re.search(r"\bmemf?\d*\b", entry[0]):
                return False
            names |= self.identifiers(entry[0])
        return True

    def copy_maps(self, dst: int, src: int, snapshot_now: bool = False):
        """整张内存图的复制：mem{dst} 及其视图取自 mem{src}；快照取自 mem{src} 的快照，
        snapshot_now 为真时取自 mem{src} 本身（barrier 之前：下一段的快照就是此刻的内存）。"""
        for base in ("mem", "memf"):
            if base == "memf" and not any(self.dtypes.get(p) == "f32" for p in self.pointers):
                continue
            self.emit(f"{base}{dst} := {base}{src};")
            self.emit(f"{base}{dst}__old := {base}{src}{'' if snapshot_now else '__old'};")
            if any((self.dtypes.get(p) == "f32") == (base == "memf") for p in self.view_ptrs):
                self.emit(f"{base}{dst}_r := {base}{src};")

    def copy_back(self, target: int):
        """分支或循环体结束时，把里面临时用的内存图并回进来之前的那张。

        之后两条路径的 lane 又用同一张图；走过 barrier 的那条路径上，这张图连同快照一起
        换成 barrier 之后的内存。
        """
        if self.seg != target:
            self.copy_maps(target, self.seg)
            self.seg = target

    def track_pure(self, name, text, kind, shape):
        """记下局部变量的定义式能不能进 barrier: 不变式。

        条件：只赋值一次、在内核体顶层、定义式里没有内存也没有别的局部变量（tile 变量与
        由参数算出来的标量）。这样不变式里出现的名字都能换成定义式，抬升成对所有地址成立的
        形式时不需要逐 lane 过程里的局部变量。
        """
        self.assigned[name] = self.assigned.get(name, 0) + 1
        pure = (self.assigned[name] == 1 and self.nested == 0 and name not in self.params
                and not re.search(r"\bmemf?\d*\b", text)
                and not (self.identifiers(text) & (self.locals - set(self.inv_defs))))
        if pure:
            self.inv_defs[name] = (text, kind, shape)
        else:
            self.inv_defs.pop(name, None)
            self.inv_bad.add(name)

    def pure_defs(self, state=None, binding=None):
        """某个 barrier 处能进不变式的局部变量 -> (展开到底的定义式, 类型, 形状)。

        定义式里的其他局部变量也换成它们的定义式，直到只剩参数、网格变量与常量。
        binding 先代进去（抬升时把 tile 变量换成地址坐标），其余局部变量再展开：
        这样 mask = offs < n 这样的定义直接变成 i < n，不必绕道程序号与 lane 下标。
        """
        inv_defs, inv_bad, local_names = (state or (self.inv_defs, self.inv_bad, self.locals))[:3]
        loop_vars = set(state[3]) if state and len(state) > 3 else set()
        raw = {name: entry for name, entry in inv_defs.items()
               if name not in inv_bad
               and not (self.identifiers(entry[0])
                        & (inv_bad | (local_names - set(inv_defs) - loop_vars)))}
        if binding:
            raw = {name: (_substitute(text, {n: e[0] for n, e in binding.items()}), kind, shape)
                   for name, (text, kind, shape) in raw.items()}
        out = {}
        for name, (text, kind, shape) in raw.items():
            for _ in range(len(raw)):
                expanded = _substitute(text, {n: raw[n][0] for n in raw if n != name})
                if expanded == text:
                    break
                text = expanded
            out[name] = (text, kind, shape)
        return out

    def invariant(self, node, state=None, binding=None, views=True, offsets=None, peers=None, entry=()):
        """把一行 barrier:（或其中的一部分）翻译成 Boogie++ 文本。

        state 是某个 barrier 处的局部变量快照 (inv_defs, inv_bad, locals)；binding 把 tile
        变量换成给定的坐标；offsets 把某次 read(p, e) 的偏移 e 换成给定的地址文本（抬升成
        "在这个地址上成立"时用）；views=False 时 read() 不走只读视图；entry 里的 read 读入口时的内存。
        """
        defs = dict(self.pure_defs(state, binding))
        defs.update(binding or {})
        saved = (self.spec_mode, self.inv_mode, self._inv_defs, self.inv_views, self._inv_offsets,
                 self._inv_loop_vars, self._inv_peers, self._inv_entry)
        self.spec_mode = self.inv_mode = True
        self._inv_defs, self.inv_views = defs, views
        self._inv_offsets = offsets or {}
        self._inv_peers = peers or {}
        self._inv_entry = set(entry)
        self._inv_loop_vars = set(state[3]) if state and len(state) > 3 else set()
        try:
            return self.boolean(_parse_expr(node) if isinstance(node, str) else node)
        finally:
            (self.spec_mode, self.inv_mode, self._inv_defs, self.inv_views, self._inv_offsets,
             self._inv_loop_vars, self._inv_peers, self._inv_entry) = saved

    def inv_arith(self, node, state=None):
        """不变式里一个算术表达式的文本（与 invariant 用同一套规则）。"""
        saved = (self.spec_mode, self.inv_mode, self._inv_defs, self.inv_views, self._inv_loop_vars)
        self.spec_mode = self.inv_mode = True
        self._inv_defs, self.inv_views = self.pure_defs(state), False
        self._inv_loop_vars = set(state[3]) if state and len(state) > 3 else set()
        try:
            return self.arith(node)
        finally:
            self.spec_mode, self.inv_mode, self._inv_defs, self.inv_views, self._inv_loop_vars = saved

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
