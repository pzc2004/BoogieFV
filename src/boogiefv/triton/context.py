"""内核的翻译上下文：把规约行、参数、指针类型、网格等整理成后面各阶段共用的一个结构。"""

import ast
import re
from dataclasses import dataclass, field
from .model import OVERFLOW_RANGES, TritonError
from .syntax import _barrier_calls, _free_names, _is_constexpr, _parse_expr, _uses_two_d
from .translator import Translator


@dataclass
class KernelContext:
    """翻译一个内核时各阶段共用的信息。"""
    kernel: object                 # ast.FunctionDef
    spec: dict                     # docstring 里解析出的规约
    two_d: bool
    params: list                   # 全部参数名
    consts: dict                   # constexpr 参数 -> 具体值
    pointers: list                 # 指针参数
    scalars: list                  # 除 constexpr 外的参数（指针也算在内）
    dtypes: dict                   # 指针或标量参数 -> "f32"（缺省 int）
    floats: list                   # f32 指针
    sizes: dict                    # 指针 -> 大小表达式
    disjoint_facts: list           # disjoint: 声明的区间不重叠
    assumes: list                  # assumes: 行
    requires: list                 # requires: 行（可以引用读内存之前定义的内核变量）
    covers: dict                   # 指针 -> (地址表达式, 范围, 自由坐标)
    declared: set                  # 声明了不重叠的指针对
    grid: dict = field(default_factory=dict)       # 网格变量名 -> 上界文本
    overflow: str = None                           # int32 / int64 / f32
    fresh: list = field(default_factory=list)      # 内存图与入口时相同：mem == mem__old …
    segmented: bool = False                        # 内核里有 tl.debug_barrier：按段验证
    segments: int = 1                              # 内存图的张数（逐 lane 过程翻译完才知道）
    barrier_ids: dict = field(default_factory=dict)  # id(tl.debug_barrier() 调用节点) -> 第几个 barrier
    locks: set = field(default_factory=set)          # locks: 声明的锁指针（至多一把）
    lock_protected: set = field(default_factory=set)  # lock_invariant: 里读到的指针：只能在临界区里访问
    rank: object = None                            # P2P：本内核实例是哪个 rank（编译期常量）
    peers: object = None                           # P2P：一共几个 rank
    symmetric: set = field(default_factory=set)    # symmetric: 声明的对称缓冲区（每个 rank 上都有一份）

    def scalar_decl(self, name):
        """过程参数里的声明：指针参数总是 int（地址）；dtype: 标量 = f32 声明浮点标量。"""
        if name not in self.pointers and self.dtypes.get(name) == "f32":
            return f"{name}: f32"
        return f"{name}: int"

    def viewable(self, p, written, sum_ptrs):
        """指针 p 能不能在 ensures 里通过只读视图读：没被写、与所有被写指针声明了不重叠，
        并且是 f32 指针或被 sum(p, a, b) 用到。"""
        return (p not in written and (self.dtypes.get(p) == "f32" or p in sum_ptrs)
                and all(frozenset((p, q)) in self.declared for q in written))

    def view_facts(self, ptrs):
        """只读视图与内存相等：memf_r == memf / mem_r == mem。"""
        return ((["memf_r == memf"] if any(self.dtypes.get(p) == "f32" for p in ptrs) else [])
                + (["mem_r == mem"] if any(self.dtypes.get(p) != "f32" for p in ptrs) else []))


def kernel_context(kernel, spec: dict, overflow: str = None, rank=None, peers=None,
                   symmetric=()) -> KernelContext:
    """读参数与规约行，翻译 size / assumes / requires / covers，检查各行引用的名字。

    rank / peers / symmetric 是 P2P 的信息（见 p2p.py）：规约行里也可以用 triton_dist.rank()。
    """
    two_d = _uses_two_d(kernel)
    calls = _barrier_calls(kernel)
    barriers = len(calls)
    barrier_ids = {id(n): k for k, n in enumerate(calls)}
    if len(spec["barrier"]) != barriers:
        raise TritonError(f"内核里有 {barriers} 个 tl.debug_barrier，需要写 {barriers} 行 barrier:"
                          f"（每个 barrier 一行，现在 {len(spec['barrier'])} 行）")
    segmented = barriers > 0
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

    # 初始环境：只有参数和常量，用来翻译 requires / assumes / size / covers
    init = Translator(pointers, consts, {}, two_d=two_d, dtypes=dtypes, segmented=segmented,
                      rank=rank, peers=peers, symmetric=symmetric)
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
    # requires 可以引用内核变量（mask、offsets 等），但只能是第一次读内存之前定义的那些。
    # 没有 requires: 行时不必重放：重放只到第一次读内存为止，分支里有赋值就会报
    # "requires 里不能引用定义在 if 分支里的变量"，与 requires 无关
    requires = []
    if spec["requires"]:
        pre = Translator(pointers, consts, {}, inline=True, two_d=two_d, freeze_at_load=True,
                         dtypes=dtypes, segmented=segmented, barrier_ids=barrier_ids,
                         rank=rank, peers=peers, symmetric=symmetric)
        pre.setup(params)
        for stmt in kernel.body:
            pre.stmt(stmt)
        requires = [pre.boolean(_parse_expr(text)) for text in spec["requires"]]
    covers = {}
    # 坐标：既不是内核参数、也不是前端引入的符号量的名字。几行 covers: 可以共用坐标名
    # （两个指针铺的是同一块地址空间）：先全部认出来，再一起放进环境
    free_names = {ptr: list(dict.fromkeys(n for n in _free_names(_parse_expr(addr_text))
                                          + _free_names(_parse_expr(cond_text))
                                          if n not in init.env and not n.startswith("__")))
                  for ptr, (addr_text, cond_text) in spec["covers"].items()}
    for free in free_names.values():
        for name in free:
            init.env[name] = (name, "int", ())
    for ptr, (addr_text, cond_text) in spec["covers"].items():
        covers[ptr] = (init.arith(_parse_expr(addr_text)), init.boolean(_parse_expr(cond_text)),
                       free_names[ptr])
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

    for ptr in spec["locks"]:
        if ptr not in pointers:
            raise TritonError(f"locks: 指向的不是指针参数 {ptr}")
    if len(spec["locks"]) > 1:
        raise TritonError("locks: 暂只支持一把锁")
    protected = set()
    if spec["lock_invariant"]:
        if not spec["locks"]:
            raise TritonError("lock_invariant: 需要先写 locks: 声明它属于哪把锁")
        if segmented:
            raise TritonError("lock_invariant: 暂不支持与 tl.debug_barrier 同用")
        protected = set(re.findall(r"\b(?:read|sum)\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,",
                                   spec["lock_invariant"]))
        if not protected:
            raise TritonError("lock_invariant: 里要写受保护的数据：read(指针, 偏移)")
        for ptr in sorted(protected):
            if ptr not in pointers:
                raise TritonError(f"lock_invariant: 里的 {ptr} 不是指针参数")
            if ptr in spec["locks"]:
                raise TritonError("lock_invariant: 不能读锁指针本身")
    overflow = spec["overflow"] or overflow
    if overflow is not None and overflow not in OVERFLOW_RANGES and overflow != "f32":
        raise TritonError(f"overflow: 只支持 int32 / int64 / f32，遇到 {overflow!r}")
    fresh = ["mem == mem__old"] + (["memf == memf__old"] if floats else [])
    return KernelContext(
        kernel=kernel, spec=spec, two_d=two_d, params=params, consts=consts, pointers=pointers,
        scalars=scalars, dtypes=dtypes, floats=floats, sizes=sizes, disjoint_facts=disjoint_facts,
        assumes=assumes, requires=requires, covers=covers,
        declared={frozenset(pair) for pair in spec["disjoint"]},
        overflow=overflow, fresh=fresh, segmented=segmented, segments=barriers + 1,
        barrier_ids=barrier_ids, locks=set(spec["locks"]), lock_protected=protected,
        rank=rank, peers=peers, symmetric=set(symmetric))


def probe_grid(ctx: KernelContext) -> Translator:
    """先空跑一遍内核体，拿到网格变量（__pid / __lane 及其上界），并定下只读视图用到的指针。

    网格变量的范围要写进循环不变式，所以必须先知道有哪些网格变量。视图与内存相等这件事
    也要进循环不变式，所以同样先定下来（只用到空跑时已知的写入集合与 tl.sum 的输入）。
    """
    kernel, spec = ctx.kernel, ctx.spec
    loops = [n for n in ast.walk(kernel) if isinstance(n, ast.For)]
    probe = Translator(ctx.pointers, ctx.consts, ctx.sizes, two_d=ctx.two_d, dtypes=ctx.dtypes,
                       invariants=spec["invariant"], single_loop=len(loops) <= 1,
                       segmented=ctx.segmented, barrier_ids=ctx.barrier_ids, locks=ctx.locks,
                       rank=ctx.rank, peers=ctx.peers, symmetric=ctx.symmetric)
    probe.setup(ctx.params)
    for stmt in kernel.body:
        probe.stmt(stmt)
    if not any(name.startswith("__lane") for name in probe.grid):
        raise TritonError("需要内核用 tl.arange 定义 lane 空间")
    ctx.grid = probe.grid
    return probe
