"""旁条件：不重叠、覆盖性、读写独立。

按分支组合逐条路径在内联模式下重放内核体，拿到只含参数和网格变量的地址表达式，
再为每对写入、每个输出指针、每对读写各生成一条过程。
"""

import re
from dataclasses import dataclass
from .model import TritonError
from .syntax import _all_lines, _parse_expr, _rename, _substitute, _tile_offset


@dataclass
class SideEnv:
    """生成旁条件时共用的文本。"""
    ctx: object                 # KernelContext
    graph: object               # 先后顺序图（concurrency.Graph）：只对图上无序的访问对生成旁条件
    inl: object                 # 第一条路径的 Translator：算 tiles: 提示里的表达式
    inl_stores: list            # 各条路径上的写入（含原子操作）
    inl_loads: list             # 各条路径上的读取（含原子操作）
    side_scalars: str           # 旁条件过程的标量参数
    side_hyps: list             # 旁条件的前提：内存图不变、assumes、disjoint: 声明
    copies: list                # 两份网格变量 __pid0_1 / __pid0_2 …
    differ: str                 # 两份网格变量不全相同
    exists: str                 # 存在量词的绑定变量

    def ranges(self, suffix):
        grid = self.ctx.grid
        return " && ".join(f"0 <= {v}{suffix} && {v}{suffix} < {grid[v]}" for v in grid)

    def lane_facts(self, suffix):
        """内核的前条件是对每个 (pid, lane) 说的：落在范围内就成立。"""
        grid_names = list(self.ctx.grid)
        return [f"({self.ranges(suffix)}) ==> ({_rename(r, suffix, grid_names)})"
                for r in self.ctx.requires]

    def guard(self, a, suffix):
        """这次写入/读取实际发生的条件：路径条件 && 掩码 && 落在声明的缓冲区范围内。"""
        parts = list(a.path) + ([a.mask] if a.mask else [])
        size = self.ctx.sizes.get(a.ptr)
        if size is not None:
            parts.append(f"0 <= {a.index} - {a.ptr} && {a.index} - {a.ptr} < {size}")
        text = " && ".join(f"({part})" for part in parts) if parts else "true"
        return _rename(text, suffix, list(self.ctx.grid))

    def differ_for(self, *accesses):
        """写-写冲突只可能发生在两次写入依赖的网格变量不同的那些 (pid, lane) 之间。

        一次写入的地址、掩码和值都与某些 lane 无关时（比如按行归约后写回一行），这些 lane
        写的是同一个地址、同一个值，不算冲突；所以只对相关的变量要求"不同的元组写不同的地址"。
        """
        grid_names = list(self.ctx.grid)
        used = set()
        for a in accesses:
            used |= set(a.support) if a.support is not None else set(grid_names)
        return " || ".join(f"{v}_1 != {v}_2" for v in grid_names if v in used) or "false"


def build_side_conditions(ctx, inl_paths, graph, lifted=None):
    """为内核生成全部旁条件，返回 (过程列表, {过程名: 行号映射})。

    graph 是并发层建的先后顺序图：不重叠与读写独立只为图上无序的访问对生成（图上有先后的
    两个访问，比如隔着 barrier，不会同时发生）。lifted 是 barrier 不变式抬升用到的指针
    （见 concurrency.lift_barrier_invariants）：每个指针在那一段里要单独证一遍覆盖性。
    """
    inl = inl_paths[0]
    # 旁条件的前提：内核自己的假设，加上 disjoint: 声明的区间不重叠。
    # 内存图只在地址依赖读入的数据、或前条件提到内存时才需要声明。
    texts = [text for path in inl_paths for a in path.accesses
             for text in (a.index, a.mask or "") + tuple(a.path)] + ctx.requires
    needs_mem = any(re.search(r"\bmemf?\d*(__old)?\b", text) for text in texts)
    bound_params = ["n_programs0", "n_programs1"]   # 两个轴的启动程序数总是声明，规约里可以直接引用
    def map_decls(base, value):
        # 键是地址（int），值是元素类型
        if not ctx.segmented:
            return [f"{base}: [int]{value}", f"{base}__old: [int]{value}"]
        out = []
        for k in range(ctx.segments):
            out += [f"{base}{k}: [int]{value}", f"{base}{k}__old: [int]{value}"]
        return out + [f"{base}__entry: [int]{value}"]

    fresh = ctx.fresh
    if ctx.segmented:
        fresh = [f"{base}0 == {base}0__old" for base in ("mem", "memf") if base == "mem" or ctx.floats] \
            + [f"{base}0__old == {base}__entry" for base in ("mem", "memf") if base == "mem" or ctx.floats]
    side_scalars = ", ".join([ctx.scalar_decl(p) for p in ctx.scalars + bound_params]
                             + (map_decls("mem", "int") if needs_mem else [])
                             + (map_decls("memf", "f32") if needs_mem and ctx.floats else []))
    side_hyps = (fresh if needs_mem else []) + ctx.assumes + ctx.disjoint_facts
    grid_names = list(ctx.grid)
    # 原子操作既是写也是读：放进两个列表，冲突检查时两个都是原子就跳过
    env = SideEnv(
        ctx=ctx, graph=graph, inl=inl,
        inl_stores=[a for path in inl_paths for a in path.accesses if a.kind in ("store", "atomic")],
        inl_loads=[a for path in inl_paths for a in path.accesses if a.kind in ("load", "atomic")],
        side_scalars=side_scalars, side_hyps=side_hyps,
        copies=[f"{v}_1: int" for v in grid_names] + [f"{v}_2: int" for v in grid_names],
        differ=" || ".join(f"{v}_1 != {v}_2" for v in grid_names),
        exists=", ".join(f"{v}: int" for v in grid_names))
    procedures, line_maps = [], {}
    _disjoint(env, procedures, line_maps)
    _coverage(env, procedures, line_maps, env.inl_stores, "")
    _independence(env, procedures, line_maps)
    for info in lifted or []:
        for ptr in info["ptrs"]:
            stores = [a for a in env.inl_stores
                      if env.graph.phase_of(a) == info["seg"] and a.ptr == ptr]
            _coverage(env, procedures, line_maps, stores, f"_seg{info['seg']}")
    return procedures, line_maps


def _head(env, name):
    """两条网格变量副本的公共过程头：参数与两份范围。"""
    return [f"procedure {name}({env.side_scalars}, {', '.join(env.copies)})",
            f"  requires {env.ranges('_1')};", f"  requires {env.ranges('_2')};"]


def _disjoint(env, procedures, line_maps):
    """不重叠：任意两次写入之间（不同路径、不同指针也算），只要来自不同的 (pid, lane)。

    只比较图上无序的写入：barrier 之后的写入看到的是 barrier 之前所有 lane 写完的内存。
    """
    kernel, grid_names = env.ctx.kernel, list(env.ctx.grid)
    for k, a in enumerate(env.inl_stores, 1):
        for k2, b in enumerate(env.inl_stores, 1):
            if a.kind == "atomic" and b.kind == "atomic":
                continue   # 原子操作之间允许命中同一个地址
            ea, eb = env.graph.event_of(a), env.graph.event_of(b)
            if not env.graph.unordered(ea, eb):
                continue   # 图上这两个访问之间有先后（隔着 barrier），不存在同时写
            name = f"{kernel.name}_disjoint_{k}" if k == k2 else f"{kernel.name}_disjoint_{k}_{k2}"
            lines = _head(env, name)
            lines.append(f"  // 图上无序：{ea} 与 {eb}")
            lines += [f"  requires {c};" for c in env.side_hyps + env.lane_facts("_1")
                      + env.lane_facts("_2")]
            lines.append(f"  ensures (({env.differ_for(a, b)}) && ({env.guard(a, '_1')})"
                         f" && ({env.guard(b, '_2')}))"
                         f" ==> ({_rename(a.index, '_1', grid_names)}"
                         f" != {_rename(b.index, '_2', grid_names)});")
            lines.append("{ }")
            procedures.append((name, "\n".join(lines)))
            line_maps[name] = _all_lines("\n".join(lines), a.line)


def _coverage(env, procedures, line_maps, stores, prefix):
    """覆盖性：按指针合并各条路径上的写入——地址空间里的每个地址至少被其中一次写入覆盖。

    不带 prefix 时是整个内核的覆盖性（各段的写入合在一起）；带 prefix 时只算 stores
    （某一段的写入），用来支撑 barrier 不变式的抬升。
    """
    ctx = env.ctx
    kernel, spec, grid, sizes = ctx.kernel, ctx.spec, ctx.grid, ctx.sizes
    groups = {}
    for k, a in enumerate(stores, 1):
        groups.setdefault(a.ptr, []).append((k, a))
    for ptr, group in groups.items():
        k0, first = group[0]
        name = f"{kernel.name}{prefix}_cover_{k0}"
        if ptr in ctx.covers:
            addr, cond, free = ctx.covers[ptr]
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
            if ctx.two_d:
                raise TritonError(f"二维内核需要用 covers: 和 tiles: 声明 {ptr} 的输出地址空间")
            addr, cond, free = "i", f"0 <= i && i < {size}", ["i"]
            # 偏移形如 程序号 * 块长 + lane 时自动取见证，不需要存在量词
            tiles = [_tile_offset(a.offset) for _, a in group]
            canonical = all(t is not None and t == tiles[0] and t[1] == 0 for t in tiles)
            hints = {"i": ("tile", tiles[0]) if canonical else None}
        extra = "".join(f", {n}: int" for n in free)
        head = f"procedure {name}({env.side_scalars}{extra})"
        req = [f"  requires {cond};"]
        if all(hint is not None for hint in hints.values()):
            lines = _coverage_with_witness(env, head, req, ptr, addr, free, hints, group)
        else:
            # 存在量词形式：内核的前条件对范围内每个 (pid, lane) 都成立，并进量词里
            facts = " && ".join(f"({r})" for r in ctx.requires) or "true"
            goals = " || ".join(f"(({env.guard(a, '')}) && {a.index} == {ptr} + ({addr}))"
                                for _, a in group)
            lines = [head] + req + [f"  requires {c};" for c in env.side_hyps]
            lines.append(f"  ensures exists {env.exists} ::"
                         f" ({env.ranges('')} && ({facts}) && ({goals}));")
            lines.append("{ }")
        procedures.append((name, "\n".join(lines)))
        line_maps[name] = _all_lines("\n".join(lines), first.line)


def _coverage_with_witness(env, head, req, ptr, addr, free, hints, group):
    """显式见证：坐标 c 落在 pid * A + lane 形式的 tile 偏移上时，取
    pid = min(c div A, 程序数 - 1)、lane = c - pid * A。这个取法在
    "存在某个 (pid, lane) 写到 c" 成立时一定能取到，所以断言失败就是真的没覆盖到。"""
    ctx = env.ctx
    grid, grid_names = ctx.grid, list(ctx.grid)
    witness, decls, setup = {}, [], []
    for coord in free:
        kind, hint = hints[coord]
        tile = hint if kind == "tile" else _tile_offset(env.inl.arith(_parse_expr(hint)))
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
            if any(re.search(r"\b" + v + r"\b", a.index + " " + env.guard(a, "")) for _, a in group)]
    if any(v not in witness for v in used):
        raise TritonError(f"tiles: 没有覆盖 {ptr} 地址里用到的全部轴")
    goals = " || ".join(f"(({_substitute(env.guard(a, ''), witness)})"
                        f" && {_substitute(f'{a.index} == {ptr} + ({addr})', witness)})"
                        for _, a in group)
    w_ranges = " && ".join(f"0 <= {witness[v]} && {witness[v]} < {grid[v]}" for v in used)
    inside = " && ".join([w_ranges, f"({goals})"])
    w_facts = [f"({w_ranges}) ==> ({_substitute(r, witness)})" for r in ctx.requires]
    lines = [head] + req + [f"  requires {c};" for c in env.side_hyps + w_facts]
    lines += ["{"] + decls + setup + [f"  assert {inside};", "}"]
    return lines


def _independence(env, procedures, line_maps):
    """读写独立：其他 lane（可能走另一条路径、写到另一个指针）的写入不能命中本 lane 的读取。

    只比较图上无序的读写：隔着 barrier 的写入发生在读取之前，是有意的数据传递。
    """
    kernel, grid_names = env.ctx.kernel, list(env.ctx.grid)
    for li, l in enumerate(env.inl_loads, 1):
        for k, a in enumerate(env.inl_stores, 1):
            if l.kind == "atomic" and a.kind == "atomic":
                continue
            el, ea = env.graph.event_of(l), env.graph.event_of(a)
            if not env.graph.unordered(el, ea):
                continue
            name = f"{kernel.name}_indep_{li}_{k}"
            lines = _head(env, name)
            lines.append(f"  // 图上无序：{el} 与 {ea}")
            lines += [f"  requires {c};" for c in env.side_hyps + env.lane_facts("_1")
                      + env.lane_facts("_2")]
            lines.append(f"  ensures (({env.differ}) && ({env.guard(l, '_1')})"
                         f" && ({env.guard(a, '_2')}))"
                         f" ==> ({_rename(l.index, '_1', grid_names)}"
                         f" != {_rename(a.index, '_2', grid_names)});")
            lines.append("{ }")
            procedures.append((name, "\n".join(lines)))
            line_maps[name] = _all_lines("\n".join(lines), l.line)
