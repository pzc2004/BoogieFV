"""并发层：在 Triton 前端和 Boogie++ 之间，把内核的并发结构显式化成一张先后顺序图。

一个内核的并发单位是 (pid, lane)，每个 lane 把内核体执行一遍。所以图上的节点不是
"某一次执行"，而是内核体里的一次访存：每个 lane 都会执行它。边带条件，说明它在哪些
lane 之间成立：

  po    同一条路径上相邻的两次访存，条件是"同一个 lane"；
  sync  tl.debug_barrier() 隔开的两个阶段，条件是"同一个程序里的两个 lane"。Triton 的
        tl.debug_barrier() 是 block 级的同步（PTX 的 bar.sync），只保证同一个程序（block）
        里的线程都到齐；不同程序之间没有先后，跨程序的数据传递要靠 kernel 启动的边界
        （launch: 的不同阶段）。

a hb b 当且仅当图上有一条从 a 到 b 的路径，且路径上的边在给定的两个 lane 之间都成立。
没有 hb 路径的一对冲突访问就是竞态：旁条件（side_conditions.py）为它们生成"地址互不相同"
的证明义务。

阶段是 sync 边隔开的层：同一阶段内的访存互相无序，各用一张内存图；下一阶段开始时，本
程序在上一段写完的内存对它的所有 lane 可见。阶段之间的事实（barrier: 行）先按逐 lane 的
结论验证，再由抬升过程变成"本程序的 tile 里每个地址都成立"的形式（lift_barrier_invariants）。

这张图现在只有两种边（程序顺序、barrier 的段序）。barrier 在与 lane 无关的分支里时，sync
边只连走过它的路径；循环体里的 barrier 每轮一次，同一个程序里不同轮次的访存因此有先后。
"""
import ast
import itertools
from dataclasses import dataclass

from .model import TritonError
from .syntax import _func_name, _parse_expr, _substitute

KINDS = {"load": "读", "store": "写"}
ATOMIC_NAMES = {"add": "原子加", "max": "原子 max", "min": "原子 min",
                "xchg": "原子交换", "cas": "原子比较交换"}
COMMUTATIVE = {"add", "max", "min"}   # 同地址上任意顺序串行化的结果相同

LANE = "lane"        # 同一个 lane
PROGRAM = "program"  # 同一个程序（block）里的两个 lane
DEVICE = "device"    # 不同程序里的两个 lane


@dataclass(frozen=True, eq=False)
class Event:
    """图上的一个节点：内核体里的一次访存（每个 lane 都会执行一遍）。"""
    path: int            # 来自哪条分支路径的内联重放
    order: int           # 在这条路径上是第几次访存
    phase: int           # 所在阶段
    access: object       # 前端记录的原始访存（Access：地址、掩码、路径条件、源码行号）

    @property
    def kind(self) -> str:
        return self.access.kind

    def __str__(self) -> str:
        kind = ATOMIC_NAMES.get(self.access.op, "原子操作") if self.kind == "atomic" \
            else KINDS.get(self.kind, self.kind)
        return f"第 {self.access.line} 行{kind} {self.access.ptr}"


@dataclass(frozen=True)
class Barrier:
    """两个阶段之间的同步点（图上的中间节点）。"""
    index: int           # 第几个 barrier（0 起）：隔开阶段 index 与 index + 1
    line: int            # 内核源码行号
    invariant: str       # 对应的 barrier: 行


@dataclass(frozen=True)
class Edge:
    src: object          # Event 或 Barrier
    dst: object
    kind: str            # "po" | "sync"
    scope: str           # 边在哪些 lane 之间成立：LANE | PROGRAM | DEVICE


def _holds(edge_scope: str, scope: str) -> bool:
    """scope 描述的那两个 lane 之间，这条边成不成立。"""
    return (edge_scope == DEVICE or edge_scope == scope
            or (edge_scope == PROGRAM and scope == LANE))


class Graph:
    """先后顺序图：节点是访存与 barrier，边是程序顺序与同步。"""

    def __init__(self, events, barriers, edges, path_barriers=None):
        self.events = events
        self.barriers = barriers
        self.edges = edges
        self.path_barriers = path_barriers or []   # 每条路径依次经过哪几个 barrier
        self._out = {}
        for edge in edges:
            self._out.setdefault(edge.src, []).append(edge)
        self._by_access = {id(event.access): event for event in events}
        self._cache = {}

    @classmethod
    def build(cls, inl_paths, invariants=()):
        """按各条分支路径的内联重放结果建图。"""
        events = []
        for p, path in enumerate(inl_paths):
            for order, access in enumerate(path.accesses):
                events.append(Event(p, order, access.seg, access))
        # barrier 可以只在部分路径上（与 lane 无关的分支里）：图上的 barrier 节点按源码顺序编号，
        # 每条路径记下自己依次经过哪几个；sync 边只连同一条路径上 barrier 两边的访存
        lines = {}
        for path in inl_paths:
            lines.update(path.barrier_lines)
        barriers = [Barrier(k, lines[k], invariants[k] if k < len(invariants) else None)
                    for k in sorted(lines)]
        by_index = {barrier.index: barrier for barrier in barriers}
        edges = []
        path_barriers = []
        for p, path in enumerate(inl_paths):
            path_events = [e for e in events if e.path == p]
            previous = None
            for event in path_events:
                if previous is not None:
                    edges.append(Edge(previous, event, "po", LANE))
                previous = event
            path_barriers.append(list(path.path_barriers))
            for position, k in enumerate(path.path_barriers):
                barrier = by_index[k]
                for event in path_events:
                    if event.phase == position:
                        edges.append(Edge(event, barrier, "sync", PROGRAM))
                    elif event.phase == position + 1:
                        edges.append(Edge(barrier, event, "sync", PROGRAM))
        return cls(events, barriers, edges, path_barriers)

    # ---- 查询 ----

    def happens_before(self, a, b, scope: str = PROGRAM) -> bool:
        """a 在 b 之前。scope 说明 a 与 b 由哪两个 lane 执行：LANE 是同一个 lane，PROGRAM 是
        同一个程序里的两个 lane，DEVICE 是不同程序里的两个 lane。"""
        key = (a, b, scope)
        if key not in self._cache:
            seen, stack, found = {a}, [a], False
            while stack and not found:
                for edge in self._out.get(stack.pop(), ()):
                    if not _holds(edge.scope, scope):
                        continue
                    if edge.dst is b:
                        found = True
                        break
                    if edge.dst not in seen:
                        seen.add(edge.dst)
                        stack.append(edge.dst)
            self._cache[key] = found
        return self._cache[key]

    def unordered(self, a, b, scope: str = PROGRAM) -> bool:
        """在 scope 描述的两个 lane 之间，a 与 b 没有任何先后顺序。"""
        return not self.happens_before(a, b, scope) and not self.happens_before(b, a, scope)

    @staticmethod
    def conflicts(a, b) -> bool:
        """两次访存是否冲突：至少一个是写。

        同一地址上的两次同种可交换原子操作（加、max、min）不算冲突：硬件把原子更新串行化，
        最终结果与顺序无关。不同种的原子操作、以及不可交换的原子操作（交换、比较交换：结果
        取决于顺序）之间算冲突，和普通的写–写一样要证地址不同。
        """
        if a.kind == "atomic" and b.kind == "atomic":
            return a.access.op not in COMMUTATIVE or a.access.op != b.access.op
        return a.kind != "load" or b.kind != "load"

    def race_obligations(self) -> list:
        """互相无序的冲突访问对 (a, b, scope)，按节点顺序排好（同一个节点与自己也算一对）。

        同一阶段里的访问对在 PROGRAM 和 DEVICE 两种关系下都无序，各算一条。
        """
        out = []
        for i, a in enumerate(self.events):
            for b in self.events[i:]:
                if self.conflicts(a, b):
                    out += [(a, b, scope) for scope in (PROGRAM, DEVICE)
                            if self.unordered(a, b, scope)]
        return out

    def conflict_scope(self, a, b) -> str:
        """旁条件按 lane 关系生成，这个方法给出访问对 (a, b) 需要哪种"不同"：

        "lanes"     同一个程序里的两个 lane 之间也无序：两者的 (pid, lane) 都要不同；
        "programs"  同一个程序里有先后（隔着 barrier），只有不同程序之间无序：pid 不同即可；
        None        有先后，或者不冲突，不用生成旁条件。
        """
        if not self.conflicts(a, b):
            return None
        if self.unordered(a, b, PROGRAM):
            return "lanes"
        return "programs" if self.unordered(a, b, DEVICE) else None

    def event_of(self, access):
        return self._by_access[id(access)]

    def phase_of(self, access) -> int:
        return self._by_access[id(access)].phase

    def before(self, access, barrier_index: int) -> bool:
        """这次访存是不是就在第 barrier_index 个 barrier 之前（它的路径经过那个 barrier）。"""
        event = self._by_access[id(access)]
        sequence = self.path_barriers[event.path]
        return event.phase < len(sequence) and sequence[event.phase] == barrier_index

    def phases(self) -> list:
        """各阶段包含的节点。"""
        return [[e for e in self.events if e.phase == k] for k in range(len(self.barriers) + 1)]


# ---- 逐 lane 过程里各阶段的内存图 ----

def phase_decls(ctx, view_ptrs) -> list:
    """各阶段的内存图声明：每段一张 mem{k} 和它的快照 mem{k}__old（frame 条件用），
    mem__entry 是内核入口时的内存（old_read 读它），视图 mem{k}_r 读的是各段开始时的内存。"""
    bases = [("mem", "int")] + ([("memf", "f32")] if ctx.floats else [])
    float_views = any(ctx.dtypes.get(p) == "f32" for p in view_ptrs)
    int_views = any(ctx.dtypes.get(p) != "f32" for p in view_ptrs)
    out = []
    for base, value in bases:
        for k in range(ctx.segments):
            out += [f"{base}{k}: [{value}]{value}", f"{base}{k}__old: [{value}]{value}"]
        out.append(f"{base}__entry: [{value}]{value}")
    for k in range(ctx.segments):
        if float_views:
            out.append(f"memf{k}_r: [int]f32")
        if int_views:
            out.append(f"mem{k}_r: [int]int")
    return out


def phase_requires(ctx, view_ptrs) -> list:
    """各阶段内存图的前条件：每段开始时 mem{k} 与它的快照相同；第 0 段的快照就是入口内存。"""
    bases = ["mem"] + (["memf"] if ctx.floats else [])
    float_views = any(ctx.dtypes.get(p) == "f32" for p in view_ptrs)
    int_views = any(ctx.dtypes.get(p) != "f32" for p in view_ptrs)
    out = []
    for k in range(ctx.segments):
        for base in bases:
            out.append(f"{base}{k} == {base}{k}__old")
        if float_views:
            out.append(f"memf{k}_r == memf{k}")
        if int_views:
            out.append(f"mem{k}_r == mem{k}")
        if k == 0:
            for base in bases:
                out.append(f"{base}0__old == {base}__entry")
    return out


def entry_frames(ctx, written, k) -> list:
    """从没有被任何 lane 写过的指针：第 k 段开始时它与内核入口时相同。

    前提是它与所有被写指针都用 disjoint: 声明了不重叠（否则别的指针的写入可能落在它上面）。
    """
    out = []
    for p in ctx.pointers:
        if p in written or p not in ctx.sizes:
            continue
        if not all(frozenset((p, q)) in ctx.declared for q in written):
            continue
        base = "memf" if ctx.dtypes.get(p) == "f32" else "mem"
        out.append(f"forall i: int :: 0 <= i && i < {ctx.sizes[p]} ==> "
                   f"{base}{k}__old[{p} + i] == {base}__entry[{p} + i]")
    return out


def phase_premises(ctx, info, written, k) -> list:
    """某个 barrier 之后、它后面那张图 k 开始时成立的事实：barrier 之前同一个程序的所有 lane
    写完的内存满足抬升后的不变式；没被任何 lane 写过的指针与入口时相同。"""
    return [info["global"]] + entry_frames(ctx, written, k)


# ---- 阶段之间的事实：barrier: 不变式的抬升 ----

def _same_expr(a: str, b: str) -> bool:
    """两段 Boogie++ 算术文本是不是同一个表达式（按语法树比较，不看括号怎么加；加法不看成加的顺序）。"""
    from ..ast_nodes import BinOp
    from ..boogie_parser import BoogieParser
    from ..parser import ParseError

    def canon(node):
        """把加法拍平并按写法排序：a + b 与 b + a、a + (b + c) 与 (a + b) + c 是同一个表达式。"""
        if isinstance(node, BinOp):
            left, right = canon(node.left), canon(node.right)
            if node.op == "+":
                terms = []
                for side in (left, right):
                    terms += side[1] if side[0] == "+" else [side]
                return ("+", tuple(sorted(terms, key=repr)))
            return ("op", node.op, left, right)
        return ("node", node)

    try:
        return canon(BoogieParser(a).parse_aexpr()) == canon(BoogieParser(b).parse_aexpr())
    except ParseError:
        return a == b


def _lane_axes(ctx):
    """lane 轴的名字和各轴的块长（tl.arange 的长度，必须是整数常量）。"""
    lanes = sorted(name for name in ctx.grid if name.startswith("__lane"))
    sizes = []
    for lane in lanes:
        bound = str(ctx.grid[lane])
        if not bound.isdigit():
            raise TritonError(f"barrier: 需要第 {lane[-1]} 维的块长是整数常量")
        sizes.append(int(bound))
    return lanes, sizes


def _pid_axes(ctx):
    return sorted(name for name in ctx.grid if name.startswith("__pid"))


def lift_barrier_invariants(ctx, body) -> list:
    """每个 barrier 的不变式抬升：逐 lane 的那一份 -> 对本程序写过的每个地址成立的形式。

    逐 lane 过程只证"本 lane 写的那几个地址满足不变式"。barrier 只同步同一个程序里的 lane，
    所以下一段能依赖的只是本程序写过的地址：不变式里 read(p, e) 的 p 在这一段被写入时，e 必须
    是本 lane 在这一段写 p 的偏移（读的是本 lane 自己写的地址）。本程序的每个 lane（各 lane 轴
    的下标取遍块长）写的是"它自己的写入偏移按这些下标算出来的地址"，逐个 lane 下标、逐次写入
    写成合取项：(地址在声明范围内) ==> 不变式在该地址成立。不用量词：带自由程序号的量词会让
    Z3 在找反例时放弃（实测 10 秒超时）。前提是这一段的写写不重叠与块内覆盖性（旁条件）：
    这个地址由本程序的这个 lane 写到、没有别的 lane 写同一个地址。

    偏移可以是任意表达式、grid 可以是任意维：地址就是那次写入自己的偏移（lane 下标换成常数，
    程序号保持符号）。指针用 size: 声明（或 covers: 的坐标就是地址）时，前提写成"地址在声明
    范围内 ==> 不变式"，并由块内覆盖性旁条件保证范围内被写到的地址确实由这个 lane 写；其它
    covers: 写法下前提就是逐 lane 的结论本身。
    """
    lanes, sizes = _lane_axes(ctx)
    out = []
    for j, text in enumerate(ctx.spec["barrier"]):
        k = body.barrier_segs[j]            # 这个 barrier 之前的内存图
        state = body.barrier_states[j]
        node = _parse_expr(text)
        stores = body.barrier_stores[j]     # 到达这个 barrier 之前、本 lane 在这张图上的写入
        written = {a.ptr for a in stores}
        defs = body.pure_defs(state)

        expanded = {name: entry[0] for name, entry in defs.items()}

        def offset_text(a):
            # 逐 lane 过程里的写入地址用的是局部变量名（offs）或它们的组合（offs_m * 4 + offs_n），
            # 不变式里换成了展开到底的定义式：两边都展开后再比
            return _substitute(a.offset, expanded)

        bound = {gen.generators[0].target.id for gen in ast.walk(node)
                 if isinstance(gen, ast.GeneratorExp) and isinstance(gen.generators[0].target, ast.Name)}
        lifted = {}     # 指针 -> (tile 变量, 声明的范围, 本 lane 的写入)
        for call in ast.walk(node):
            if not (isinstance(call, ast.Call) and _func_name(call.func) == "read"):
                continue
            ptr, offset = call.args[0], call.args[1]
            if not (isinstance(ptr, ast.Name) and ptr.id in written):
                continue   # 这一段没被写：读到的值与本段开始时相同，逐 lane 结论对全局也成立
            e_text = body.inv_arith(offset, state)
            own = [a for a in stores if a.ptr == ptr.id and _same_expr(offset_text(a), e_text)]
            if not own:
                raise TritonError(f"barrier: 里的 read({ptr.id}, …) 不是这一段里本 lane 写的地址；"
                                  f"本 lane 在这一段写 {ptr.id} 的偏移是 "
                                  f"{'、'.join(sorted({a.offset for a in stores if a.ptr == ptr.id}))}")
            range_cond = None    # (范围条件, 坐标名)：能直接换成地址的声明范围；否则不给范围形式
            if ptr.id in ctx.covers:
                addr, cond, free = ctx.covers[ptr.id]
                if len(free) == 1 and free[0] not in bound and addr.strip() == free[0]:
                    range_cond = (cond, free[0])   # 坐标就是地址：声明的范围可以直接换成地址
            elif ptr.id in ctx.sizes:
                range_cond = (f"0 <= i && i < {ctx.sizes[ptr.id]}", "i")
            else:
                raise TritonError(f"barrier: 涉及的 {ptr.id} 需要先声明 size: 或 covers:")
            lifted[ptr.id] = (call, range_cond, own)
        info = {"barrier": j, "seg": k, "guard": " && ".join(body.barrier_guards[j]) or None,
                "loop_vars": sorted(body.barrier_states[j][3]),
                "ptrs": sorted(lifted), "global": "true", "lanes": []}
        if lifted:
            saved_seg = body.seg
            try:
                # 不变式里的局部变量（mask 之类）都按见证 lane 的网格变量求值；tile 变量直接换成地址
                body.seg = k
                lane_text = body.invariant(node, state, views=False)
                for combo in itertools.product(*(range(n) for n in sizes)):
                    subst_lanes = {lane: str(c) for lane, c in zip(lanes, combo)}
                    lane_concl = _substitute(lane_text, subst_lanes)
                    for ptr, (call, range_cond, own) in sorted(lifted.items()):
                        for a in own:
                            c = _substitute(offset_text(a), subst_lanes)
                            goal = _substitute(
                                body.invariant(node, state, views=False, offsets={id(call): c}),
                                subst_lanes)
                            # 有范围形式时，下一段的前提是"地址在声明范围内 ==> 不变式"（块内覆盖性
                            # 保证这个范围里的地址确实被这个 lane 写到）；否则直接用逐 lane 的结论
                            cond = _substitute(range_cond[0], {range_cond[1]: c}) if range_cond else None
                            info["lanes"].append({"lane": lane_concl, "goal": goal, "ptr": ptr,
                                                  "coord": c, "cond": cond, "subst": subst_lanes})
            finally:
                body.seg = saved_seg
            # 下一段的前提读的是下一段开始时的内存
            rename = {f"mem{k}": f"mem{k + 1}__old", f"memf{k}": f"memf{k + 1}__old"}
            info["global"] = " && ".join(
                f"({item['cond']} ==> {_substitute(item['goal'], rename)})" if item["cond"]
                else f"({_substitute(item['goal'], rename)})" for item in info["lanes"])
        out.append(info)
    return out


def lifting_procedure(ctx, info):
    """抬升过程：对本程序的每个 lane 下标取见证 lane（程序号取本程序的，lane 下标取常数），
    假设该 lane 的逐 lane 结论成立，推出不变式在这个 lane 写到的地址处成立。
    返回 (过程名, 文本)。"""
    kernel, k = ctx.kernel, info["seg"]
    pids = _pid_axes(ctx)
    decl = [ctx.scalar_decl(p) for p in ctx.scalars]
    decl += [f"{name}: int" for name in pids]
    decl += ["n_programs0: int", "n_programs1: int", f"mem{k}: [int]int", "mem__entry: [int]int"]
    decl += [f"{name}: int" for name in info.get("loop_vars", ())]   # 循环里的 barrier：循环变量
    if ctx.floats:
        decl += [f"memf{k}: [int]f32", "memf__entry: [int]f32"]
    # 见证 lane 的前条件：对范围内每个 (pid, lane) 都成立；内存相关的前条件说的是入口时的内存
    # （逐 lane 过程里它们以第 0 段的图 mem0 出现，入口时 mem0 == mem__entry）
    entry = {name: f"{base}__entry" for base in ("mem", "memf")
             for name in (base + "0", base + "0__old", base + "0_r")}
    ranges = " && ".join(f"0 <= {name} && {name} < {ctx.grid[name]}" for name in pids)
    lines = [f"procedure {kernel.name}_barrier{k}({', '.join(decl)})",
             f"  requires {ranges};"]
    if info.get("guard"):
        lines.append(f"  requires {info['guard']};")   # 这个 barrier 在与 lane 无关的分支里
    lines += [f"  requires {c};" for c in ctx.assumes + ctx.disjoint_facts]
    lines.append("{")
    for item in info["lanes"]:
        # 见证 lane 的逐 lane 结论：逐 lane 过程对每个 lane 都验证过；本程序 tile 里的每个地址
        # 都由本程序的某个 lane 写到（块内覆盖性旁条件），没有别的 lane 写同一个地址（不重叠
        # 旁条件），所以它的结论在这块内存上成立（引理）
        facts = " && ".join(f"({_substitute(r, {**item['subst'], **entry})})" for r in ctx.requires)
        if facts:
            lines.append(f"  assume ({ranges}) ==> ({facts});")
        lines.append(f"  assume {item['lane']};")
        lines.append(f"  assert {item['goal']};")
    lines.append("}")
    return f"{kernel.name}_barrier{k}", "\n".join(lines)
