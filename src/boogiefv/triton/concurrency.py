"""并发层：在 Triton 前端和 Boogie++ 之间，把内核的并发结构显式化成一张先后顺序图。

一个内核的并发单位是 (pid, lane)，每个 lane 把内核体执行一遍。所以图上的节点不是
"某一次执行"，而是内核体里的一次访存：每个 lane 都会执行它。边带条件：

  po    同一条路径上相邻的两次访存，条件是"同一个 lane"；
  sync  barrier 隔开的两个阶段，条件是"任意两个 lane"（顶层 barrier：所有 lane 都会到）。

a hb b 当且仅当图上有一条从 a 到 b 的路径，且路径上的边在给定的两个 lane 之间都成立。
没有 hb 路径的一对冲突访问就是竞态：旁条件（side_conditions.py）为它们生成"地址互不相同"
的证明义务。

阶段是 sync 边隔开的层：同一阶段内的访存互相无序，各用一张内存图；下一阶段开始时的内存
等于上一阶段所有 lane 写完的内存。阶段之间的事实（barrier: 行）先按逐 lane 的结论验证，
再由抬升过程变成对覆盖范围内所有地址成立的形式（lift_barrier_invariants）。

这张图现在只有两种边（程序顺序、顶层 barrier 的段序）。分支或循环里的 barrier 之后要加的
是带条件的 sync 边（卫哨在所有 lane 上一致）和循环里的出现序号。
"""
import ast
from dataclasses import dataclass

from .model import TritonError
from .syntax import _func_name, _parse_expr, _substitute, _tile_offset

KINDS = {"load": "读", "store": "写", "atomic": "原子加"}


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
        return f"第 {self.access.line} 行{KINDS.get(self.kind, self.kind)} {self.access.ptr}"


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
    same_lane: bool      # True：只在同一个 lane 上成立；False：任意两个 lane 之间都成立


class Graph:
    """先后顺序图：节点是访存与 barrier，边是程序顺序与同步。"""

    def __init__(self, events, barriers, edges):
        self.events = events
        self.barriers = barriers
        self.edges = edges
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
        barriers = [Barrier(k, line, invariants[k] if k < len(invariants) else None)
                    for k, line in enumerate(inl_paths[0].barrier_lines)]
        edges = []
        for p in range(len(inl_paths)):
            previous = None
            for event in (e for e in events if e.path == p):
                if previous is not None:
                    edges.append(Edge(previous, event, "po", True))
                previous = event
        for barrier in barriers:
            for event in events:
                if event.phase == barrier.index:
                    edges.append(Edge(event, barrier, "sync", False))
                elif event.phase == barrier.index + 1:
                    edges.append(Edge(barrier, event, "sync", False))
        return cls(events, barriers, edges)

    # ---- 查询 ----

    def happens_before(self, a, b, same_lane: bool = False) -> bool:
        """a 在 b 之前。same_lane=True 表示同一个 lane（po 边可用），False 表示两个不同的
        lane（只有 sync 边可用）。"""
        key = (a, b, same_lane)
        if key not in self._cache:
            seen, stack, found = {a}, [a], False
            while stack and not found:
                for edge in self._out.get(stack.pop(), ()):
                    if edge.same_lane and not same_lane:
                        continue
                    if edge.dst is b:
                        found = True
                        break
                    if edge.dst not in seen:
                        seen.add(edge.dst)
                        stack.append(edge.dst)
            self._cache[key] = found
        return self._cache[key]

    def unordered(self, a, b) -> bool:
        """两个不同的 lane 上，a 与 b 之间没有任何先后顺序。"""
        return not self.happens_before(a, b) and not self.happens_before(b, a)

    @staticmethod
    def conflicts(a, b) -> bool:
        """两次访存是否冲突：至少一个是写；两个原子操作之间不算。"""
        if a.kind == "atomic" and b.kind == "atomic":
            return False
        return a.kind != "load" or b.kind != "load"

    def race_obligations(self) -> list:
        """互相无序的冲突访问对 (a, b)，按节点顺序排好（同一个节点与自己也算一对）。"""
        out = []
        for i, a in enumerate(self.events):
            for b in self.events[i:]:
                if self.conflicts(a, b) and self.unordered(a, b):
                    out.append((a, b))
        return out

    def event_of(self, access):
        return self._by_access[id(access)]

    def phase_of(self, access) -> int:
        return self._by_access[id(access)].phase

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


def phase_premises(ctx, lifted, written, k) -> list:
    """第 k 段（k ≥ 1）开始时成立的事实：上一段结束时所有 lane 写完的内存满足抬升后的不变式；
    没被任何 lane 写过的指针与入口时相同。"""
    return [lifted[k - 1]["global"]] + entry_frames(ctx, written, k)


# ---- 阶段之间的事实：barrier: 不变式的抬升 ----

def _same_expr(a: str, b: str) -> bool:
    """两段 Boogie++ 算术文本是不是同一个表达式（按语法树比较，不看括号怎么加）。"""
    from ..boogie_parser import BoogieParser
    from ..parser import ParseError
    try:
        return BoogieParser(a).parse_aexpr() == BoogieParser(b).parse_aexpr()
    except ParseError:
        return a == b


def lift_barrier_invariants(ctx, body) -> list:
    """每个 barrier 的不变式抬升：逐 lane 的那一份 -> 对覆盖范围内所有地址成立的形式。

    逐 lane 过程只证"本 lane 写的那几个地址满足不变式"。结合这一段的写写不重叠与覆盖性
    （旁条件），它对覆盖范围内的每个地址都成立：地址 i 由见证 lane 写到、只有它写，
    它的逐 lane 结论就是全局结论。这里为每个 barrier 算出抬升后的形式（全局形式由
    lifting_procedure 生成的证明过程来证），作为下一段的前提。

    适用条件（不满足就报错，而不是悄悄放过）：不变式里 read(p, e) 的 p 在这一段被写入时，
    e 必须是这一段写入用的 tile 变量（读的是本 lane 自己写的地址）；这一段把 p 整片写满
    （地址偏移是 <程序号> * <块长> + <lane 下标>）；涉及的指针用同一个 covers: 范围。
    """
    if set(ctx.grid) != {"__pid0", "__lane0"}:
        raise TritonError("barrier 暂只支持一维 grid 的内核")
    out = []
    for k, text in enumerate(ctx.spec["barrier"]):
        state = body.barrier_states[k]
        node = _parse_expr(text)
        stores = [a for a in body.accesses if a.seg == k and a.kind == "store"]
        written = {a.ptr for a in stores}
        lifted = {}     # 指针 -> (tile 变量, 覆盖坐标的地址表达式, 覆盖范围, 坐标名)
        for call in ast.walk(node):
            if not (isinstance(call, ast.Call) and _func_name(call.func) == "read"):
                continue
            ptr, offset = call.args[0], call.args[1]
            if not (isinstance(ptr, ast.Name) and ptr.id in written):
                continue   # 这一段没被写：读到的值与本段开始时相同，逐 lane 结论对全局也成立
            # 逐 lane 过程里的写入地址用的是局部变量名（offs），不变式里换成了定义式：两者都认
            defs = body.pure_defs(state)

            def offset_text(a):
                entry = defs.get(a.offset)
                return entry[0] if entry is not None else a.offset

            e_text = body.inv_arith(offset, state)
            own = [a for a in stores if a.ptr == ptr.id
                   and (_same_expr(offset_text(a), e_text)
                        or (isinstance(offset, ast.Name) and a.offset == offset.id))]
            if not own:
                raise TritonError(f"barrier: 里的 read({ptr.id}, …) 不是这一段里本 lane 写的地址；"
                                  f"本 lane 在这一段写 {ptr.id} 的偏移是 "
                                  f"{'、'.join(sorted({a.offset for a in stores if a.ptr == ptr.id}))}")
            if not (isinstance(offset, ast.Name) and offset.id in defs):
                raise TritonError(f"barrier: 里 read({ptr.id}, …) 的偏移必须是这一段写入用的 tile 变量")
            tiles = {_tile_offset(offset_text(a)) for a in stores if a.ptr == ptr.id}
            tile = next(iter(tiles))
            if len(tiles) != 1 or tile is None or tile[0] != 0 or tile[1] != 0:
                raise TritonError(f"barrier: 涉及的 {ptr.id} 在这一段的写入必须整片铺满"
                                  f"（偏移是 <程序号> * <块长> + <lane 下标> 的形式）")
            if ptr.id in ctx.covers:
                addr, cond, free = ctx.covers[ptr.id]
                if len(free) != 1:
                    raise TritonError(f"barrier: 涉及的 {ptr.id} 的 covers: 只能有一个坐标")
            elif ptr.id in ctx.sizes:
                addr, cond, free = "i", f"0 <= i && i < {ctx.sizes[ptr.id]}", ["i"]
            else:
                raise TritonError(f"barrier: 涉及的 {ptr.id} 需要先声明 size: 或 covers:")
            lifted[ptr.id] = (offset.id, addr, cond, free[0])
        info = {"seg": k, "ptrs": sorted(lifted), "global": "true"}
        if lifted:
            first = next(iter(lifted.values()))
            if any(rest[1:] != first[1:] for rest in lifted.values()):
                raise TritonError("barrier: 里涉及的几个指针要用同一个 covers: 范围")
            addr, cond, coord = first[1], first[2], first[3]
            bound = {gen.generators[0].target.id for gen in ast.walk(node)
                     if isinstance(gen, ast.GeneratorExp) and isinstance(gen.generators[0].target, ast.Name)}
            if coord in bound:
                raise TritonError(f"covers: 的坐标 {coord} 与 barrier: 里的量词变量重名，请换一个坐标名")
            # 见证 lane：地址 addr 落在 (pid, lane) = (addr div 块长, addr mod 块长) 上（尾块归最后一个程序）
            block = ctx.grid["__lane0"]
            pid_expr = f"ite(({addr} < (n_programs0 * {block})), ({addr} div {block}), (n_programs0 - 1))"
            lane_expr = f"({addr} - ({pid_expr}) * {block})"
            grid_map = {"__pid0": "__wp0", "__lane0": "__wl0"}
            binding = {var: (addr, "int", ()) for var, _, _, _ in lifted.values()}
            saved_seg = body.seg
            try:
                # 不变式里的局部变量（mask 之类）都按见证 lane 的网格变量求值；tile 变量直接换成 addr
                body.seg = k
                goal = _substitute(body.invariant(text, state, binding, views=False), grid_map)
                info["goal"] = goal
                info["lane"] = _substitute(body.invariant(text, state, views=False), grid_map)
                # 全局形式：只有一个约束变量 addr，读的是下一段开始时的内存
                closed = _substitute(goal, {"__wp0": pid_expr, "__wl0": lane_expr})
                closed = _substitute(closed, {f"mem{k}": f"mem{k + 1}__old", f"memf{k}": f"memf{k + 1}__old"})
                info["global"] = f"(forall {coord}: int :: {cond} ==> {closed})"
            finally:
                body.seg = saved_seg
            info.update(addr=addr, cond=cond, coord=coord)
        out.append(info)
    return out


def lifting_procedure(ctx, info):
    """抬升过程：任取覆盖范围内的一个地址 c，取写到它的见证 lane，假设该 lane 的逐 lane
    结论成立，推出不变式在 c 处成立。返回 (过程名, 文本)。"""
    kernel, k, coord = ctx.kernel, info["seg"], info["coord"]
    block = ctx.grid["__lane0"]
    decl = [ctx.scalar_decl(p) for p in ctx.scalars]
    decl += ["n_programs0: int", "n_programs1: int", f"mem{k}: [int]int", "mem__entry: [int]int"]
    if ctx.floats:
        decl += [f"memf{k}: [int]f32", "memf__entry: [int]f32"]
    decl.append(f"{coord}: int")
    grid_map = {"__pid0": "__wp0", "__lane0": "__wl0"}
    # 见证 lane 的前条件：对范围内每个 (pid, lane) 都成立；内存相关的前条件说的是入口时的内存
    # （逐 lane 过程里它们以第 0 段的图 mem0 出现，入口时 mem0 == mem__entry）
    entry = {name: f"{base}__entry" for base in ("mem", "memf")
             for name in (base + "0", base + "0__old", base + "0_r")}
    facts = " && ".join(f"({_substitute(r, {**grid_map, **entry})})" for r in ctx.requires)
    ranges = f"0 <= __wp0 && __wp0 < n_programs0 && 0 <= __wl0 && __wl0 < {block}"
    lines = [f"procedure {kernel.name}_barrier{k}({', '.join(decl)})",
             f"  requires {info['cond']};"]
    lines += [f"  requires {c};" for c in ctx.assumes + ctx.disjoint_facts]
    lines += ["{", "  var __wp0: int;", "  var __wl0: int;",
              f"  if ({coord} < n_programs0 * {block}) {{ __wp0 := {coord} div {block}; }}"
              f" else {{ __wp0 := n_programs0 - 1; }}",
              f"  __wl0 := {coord} - __wp0 * {block};"]
    # 见证 lane 的逐 lane 结论：逐 lane 过程对每个 lane 都验证过，它写的是自己的地址、
    # 这一段里没有别的 lane 写同一个地址，所以它的结论在全局内存上成立（引理）
    if facts:
        lines.append(f"  assume ({ranges}) ==> ({facts});")
    lines.append(f"  assume {_substitute(info['lane'], grid_map)};")
    lines += [f"  assert {info['goal']};", "}"]
    return f"{kernel.name}_barrier{k}", "\n".join(lines)
