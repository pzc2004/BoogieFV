"""旁条件：不重叠、覆盖性、读写独立。

按分支组合逐条路径在内联模式下重放内核体，拿到只含参数和网格变量的地址表达式，
再为每对写入、每个输出指针、每对读写各生成一条过程。
"""

import re
from dataclasses import dataclass, field
from .flags import _releases_value, flag_witness
from .model import TritonError
from .syntax import (_affine_offset, _all_lines, _linear_offset, _parse_expr, _rename,
                     _substitute, _tile_offset)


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
    programs_differ: str        # 两份程序号不同
    exists: str                 # 存在量词的绑定变量
    flags: set                  # 标志指针：只用于自旋等待与置位，不参与地址互不相同的旁条件
    ra: dict = field(default_factory=dict)   # (id(置位方在置位之前的访存), id(等待方在等待之后的访存)) -> (等待, 置位)
    locks: set = field(default_factory=set)  # locks: 声明的锁指针：获取与释放都是对同一地址的原子操作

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

    def differ_across_programs(self, *accesses):
        """隔着 barrier 的两次写入：同一个程序里的 lane 之间有先后，只有不同程序的 lane 之间
        可能同时写。相关的变量里有程序号时，两个程序号不同就要写不同的地址；与程序号无关时
        （地址和值在所有程序里都一样，或只随 lane 变）按 differ_for 处理。
        """
        grid_names = list(self.ctx.grid)
        used = set()
        for a in accesses:
            used |= set(a.support) if a.support is not None else set(grid_names)
        pids = [v for v in grid_names if v.startswith("__pid") and v in used]
        if pids:
            return " || ".join(f"{v}_1 != {v}_2" for v in pids)
        return " || ".join(f"{v}_1 != {v}_2" for v in grid_names if v in used) or "false"


SCOPE_TEXT = {"lanes": "在不同的 lane 之间", "programs": "仅在不同程序之间"}


def build_side_conditions(ctx, inl_paths, graph, lifted=None, waits=(), releases=(),
                           prior=(), aliases=()):
    """为内核生成全部旁条件，返回 (过程列表, {过程名: 行号映射}, {过程名: 这条旁条件检查什么})。

    graph 是并发层建的先后顺序图：不重叠与读写独立只为图上无序的访问对生成（图上有先后的
    两个访问，比如同一个程序里隔着 barrier 的两个访问，不会同时发生）。lifted 是 barrier
    不变式抬升用到的指针（见 concurrency.lift_barrier_invariants）：每个指针在那一段里要
    单独证一遍块内覆盖性。waits / releases 是 flags.check_flags 给出的自旋等待与置位：标志
    指针的访问不参与不重叠、覆盖性与读写独立，由 _deadlock 的死锁检查覆盖。
    """
    inl = inl_paths[0]
    # 旁条件的前提：内核自己的假设，加上 disjoint: 声明的区间不重叠。
    # 内存图只在地址依赖读入的数据、或前条件提到内存时才需要声明。
    texts = [text for path in inl_paths for a in path.accesses
             for text in (a.index, a.mask or "") + tuple(a.path)] + ctx.requires + ctx.assumes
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
        programs_differ=" || ".join(f"{v}_1 != {v}_2" for v in grid_names
                                    if v.startswith("__pid")),
        exists=", ".join(f"{v}: int" for v in grid_names),
        flags=set().union(*(path.flag_ptrs for path in inl_paths)),
        ra=_release_acquire(ctx, inl_paths, waits, releases),
        locks=set(ctx.locks))
    procedures, line_maps, labels = [], {}, {}
    _disjoint(env, procedures, line_maps, labels)
    _coverage(env, procedures, line_maps, env.inl_stores, labels)
    _independence(env, procedures, line_maps, labels)
    _deadlock(env, waits, releases, procedures, line_maps, labels, prior, aliases)
    if ctx.spec["release"]:
        _flag_init(env, waits, procedures, line_maps, labels)
    for info in lifted or []:
        j = info["barrier"]
        prefix = f"_seg{info['seg']}" if j == info["seg"] else f"_barrier{j}"
        for ptr in info["ptrs"]:
            stores = [a for a in env.inl_stores
                      if env.graph.before(a, j) and a.ptr == ptr]
            _block_coverage(env, procedures, line_maps, stores, info, prefix, labels)
    return procedures, line_maps, labels


def _release_acquire(ctx, inl_paths, waits, releases):
    """被"置位 → 等待"隔开的访存对：置位方在置位之前、等待方在等待之后的那些。

    这两个 lane 构成配对时（置位地址就是等待地址、置位方排名更小），置位之前的访存发生在等待
    之后的访存之前，不要求地址不同；不构成配对时照常要求。置位方和等待方可以走不同的分支
    路径，所以每条路径上的置位都算（各路径上同一条语句是不同的访存记录）；等待同理：同一个
    等待在几条路径上各有一个记录对象。

    只在有 release: 行时才算数：那时入口检查保证标志在入口时还没被置位，等待只能由内核里
    的置位满足。没有 release: 行时等待可能在入口时就退出，置位之前的写入未必发生在等待之后。
    """
    out = {}
    if not ctx.spec["release"]:
        return out
    for path_w in inl_paths:
        for w in path_w.waits:
            for path_r in inl_paths:
                for pos, a in enumerate(path_r.accesses):
                    if a.ptr != w.ptr or a.kind not in ("store", "atomic") or not _releases_value(w, a):
                        continue
                    for x in path_r.accesses[:pos]:
                        for y in path_w.accesses[w.position:]:
                            out[(id(x), id(y))] = (w, a)
    return out


def _not_matched(env, w, a, rel, wait) -> str:
    """两个 lane 不构成"置位 → 等待"配对：置位地址不是等待地址，或排名不是更小，或有一方没执行。"""
    names, block = list(env.ctx.grid), str(env.ctx.grid["__lane0"])
    same = f"({_rename(a.index, rel, names)}) == ({_rename(w.index, wait, names)})"
    guard_w = " && ".join(f"({_rename(cond, wait, names)})" for cond in w.path) or "true"
    rank = f"((__pid0{rel} * {block}) + __lane0{rel}) < ((__pid0{wait} * {block}) + __lane0{wait})"
    return f"!({same} && ({env.guard(a, rel)}) && ({guard_w}) && {rank})"


def _unordered_note(ea, eb, scope) -> str:
    """旁条件过程里的注释：这是图上的哪一对无序访问。"""
    note = f"  // 图上无序：{ea} 与 {eb}"
    return note if scope == "lanes" else note + "（仅在不同程序之间）"


def _ra_extra(env, a, b) -> str:
    """写–写的一对被"置位 → 等待"隔开时，加上"两个 lane 不构成配对"这个前提。"""
    if (id(a), id(b)) in env.ra:
        return " && " + _not_matched(env, *env.ra[(id(a), id(b))], rel="_1", wait="_2")
    if (id(b), id(a)) in env.ra:
        return " && " + _not_matched(env, *env.ra[(id(b), id(a))], rel="_2", wait="_1")
    return ""


def _head(env, name):
    """两条网格变量副本的公共过程头：参数与两份范围。"""
    return [f"procedure {name}({env.side_scalars}, {', '.join(env.copies)})",
            f"  requires {env.ranges('_1')};", f"  requires {env.ranges('_2')};"]


def _disjoint(env, procedures, line_maps, labels):
    """不重叠：任意两次写入之间（不同路径、不同指针也算），只要来自不同的 (pid, lane)。

    只比较图上无序且冲突的写入（同种原子操作之间不算冲突）。隔着 barrier 的两次写入在同一个
    程序里有先后，只有不同程序的 lane 之间才可能同时写：这时只要求两个程序号不同。
    """
    kernel, grid_names = env.ctx.kernel, list(env.ctx.grid)
    for k, a in enumerate(env.inl_stores, 1):
        for k2, b in enumerate(env.inl_stores, 1):
            if a.ptr in env.flags or b.ptr in env.flags:
                continue   # 标志指针：等待与置位由死锁检查覆盖
            if a.ptr in env.locks or b.ptr in env.locks or (a.cs and b.cs):
                continue   # 锁本身；或两次写入都在临界区里：互斥，有先后
            if getattr(a, "peer", None) != getattr(b, "peer", None):
                continue   # 不同 rank 的内存：地址相同也不冲突
            ea, eb = env.graph.event_of(a), env.graph.event_of(b)
            scope = env.graph.conflict_scope(ea, eb)
            if scope is None:
                continue   # 图上这两个访问之间有先后，或者不冲突（同种原子操作），不存在同时写
            differ = env.differ_for(a, b) if scope == "lanes" else env.differ_across_programs(a, b)
            name = f"{kernel.name}_disjoint_{k}" if k == k2 else f"{kernel.name}_disjoint_{k}_{k2}"
            labels[name] = f"数据竞争检查（写–写）：{ea} 与 {eb} {SCOPE_TEXT[scope]}无序，地址必须不同"
            lines = _head(env, name)
            lines.append(_unordered_note(ea, eb, scope))
            lines += [f"  requires {c};" for c in env.side_hyps + env.lane_facts("_1")
                      + env.lane_facts("_2")]
            lines.append(f"  ensures (({differ}) && ({env.guard(a, '_1')})"
                         f" && ({env.guard(b, '_2')}){_ra_extra(env, a, b)})"
                         f" ==> ({_rename(a.index, '_1', grid_names)}"
                         f" != {_rename(b.index, '_2', grid_names)});")
            lines.append("{ }")
            procedures.append((name, "\n".join(lines)))
            line_maps[name] = _all_lines("\n".join(lines), a.line)


def _coverage(env, procedures, line_maps, stores, labels):
    """覆盖性：按指针合并各条路径上的写入——地址空间里的每个地址至少被其中一次写入覆盖。

    这是整个内核的覆盖性（各段的写入合在一起）；某个 barrier 之前那一段的块内覆盖性见
    _block_coverage。
    """
    ctx = env.ctx
    kernel, spec, grid, sizes = ctx.kernel, ctx.spec, ctx.grid, ctx.sizes
    stores = [a for a in stores if getattr(a, "peer", None) is None]   # 写到别的 rank 的不要求写满
    groups = {}
    for k, a in enumerate(stores, 1):
        groups.setdefault(a.ptr, []).append((k, a))
    for ptr, group in groups.items():
        if ptr in env.flags or ptr in env.locks:
            continue   # 标志指针只写其中一部分地址（每个 lane 等的那个）；锁指针不要求写满
        k0, first = group[0]
        name = f"{kernel.name}_cover_{k0}"
        shifted, forms = False, None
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
            # 同一个指针写了好几次，偏移是 程序号 * 块长 + lane + 平移（平移各不相同）：
            # 每个地址给每次写入各取一个见证 lane，不需要存在量词
            forms = None if canonical else [_linear_offset(a.offset) for _, a in group]
            shifted = forms is not None and all(f is not None and f[:2] == (0, 0) for f in forms)
        extra = "".join(f", {n}: int" for n in free)
        head = f"procedure {name}({env.side_scalars}{extra})"
        req = [f"  requires {cond};"]
        if shifted:
            lines = _coverage_shifted(env, head, req, ptr, addr, group, forms)
        elif all(hint is not None for hint in hints.values()):
            lines = _coverage_with_witness(env, head, req, ptr, addr, free, hints, group)
        else:
            # 存在量词形式：内核的前条件对范围内每个 (pid, lane) 都成立，作为过程的前提
            # （量词），见证 lane 只需要满足范围与写入条件
            facts = [f"forall {env.exists} :: ({env.ranges('')}) ==> ({r})" for r in ctx.requires]
            goals = " || ".join(f"(({env.guard(a, '')}) && {a.index} == {ptr} + ({addr}))"
                                for _, a in group)
            lines = [head] + req + [f"  requires {c};" for c in env.side_hyps + facts]
            lines.append(f"  ensures exists {env.exists} :: ({env.ranges('')} && ({goals}));")
            lines.append("{ }")
        procedures.append((name, "\n".join(lines)))
        line_maps[name] = _all_lines("\n".join(lines), first.line)
        labels[name] = f"覆盖性检查：{ptr} 的每个地址都被某个 lane 写到"


def _block_coverage(env, procedures, line_maps, stores, info, prefix, labels):
    """块内覆盖性（某个 barrier 之前的那一段）：每个程序自己的 tile 里，声明范围内的每个
    地址都被这个程序里的某个 lane 写到。

    barrier 只同步同一个程序里的 lane，抬升 barrier: 不变式时只能依赖本程序写过的地址，
    所以要单独证这一条。逐个 lane 下标（各 lane 轴取遍块长）证：这个下标对应的地址在声明
    范围内时，本程序里有一次写入确实写到它。
    """
    ctx = env.ctx
    if not stores:
        return
    k0, first = next(enumerate(stores, 1))
    name = f"{ctx.kernel.name}{prefix}_blockcover_{k0}"
    pids = sorted(v for v in ctx.grid if v.startswith("__pid"))
    ranges = " && ".join(f"0 <= {v} && {v} < {ctx.grid[v]}" for v in pids)
    lines = [f"procedure {name}({env.side_scalars}, {', '.join(f'{v}: int' for v in pids)})",
             f"  requires {ranges};"]
    if info.get("guard"):
        lines.append(f"  requires {info['guard']};")
    lines += [f"  requires {c};" for c in env.side_hyps]
    goals = []
    for item in info["lanes"]:
        if item["ptr"] != stores[0].ptr or item["cond"] is None:
            continue
        witness = item["subst"]
        per_store = []
        for a in stores:
            target = f"{a.index} == {a.ptr} + {item['coord']}"
            per_store.append(f"(({_substitute(env.guard(a, ''), witness)})"
                             f" && {_substitute(target, witness)})")
        written = " || ".join(per_store)
        lines += [f"  requires ({ranges}) ==> ({_substitute(r, witness)});" for r in ctx.requires]
        goals.append(f"({item['cond']} ==> ({ranges} && ({written})))")
    if not goals:
        return
    lines += ["{"] + [f"  assert {goal};" for goal in goals] + ["}"]
    procedures.append((name, "\n".join(lines)))
    line_maps[name] = _all_lines("\n".join(lines), first.line)
    labels[name] = (f"块内覆盖性检查：第 {info['barrier'] + 1} 个 barrier 之前 {stores[0].ptr} "
                    f"在每个程序自己的 tile 内被写满（barrier 不变式的抬升要用）")


def _coverage_shifted(env, head, req, ptr, addr, group, forms):
    """同一个指针写了好几次（偏移是 程序号 * A + lane + 平移）：每个地址 i 给每次写入各取一个
    见证 lane，断言"至少有一次写入的见证 lane 真的写到 i"。没有量词。"""
    ctx = env.ctx
    bound = ctx.grid["__pid0"]
    decls, setup, goals, facts = [], [], [], []
    for (k, a), (_pid, _lane, block, shift) in zip(group, forms):
        pvar, lvar = f"__wp{k}", f"__wl{k}"
        coord = f"({addr} + {-shift})" if shift < 0 else f"({addr} - {shift})" if shift else addr
        decls += [f"  var {pvar}: int;", f"  var {lvar}: int;"]
        setup += [f"  if ({coord} < {bound} * {block}) {{ {pvar} := {coord} div {block}; }}"
                  f" else {{ {pvar} := {bound} - 1; }}",
                  f"  {lvar} := {coord} - {pvar} * {block};"]
        witness = {"__pid0": pvar, "__lane0": lvar}
        in_range = f"0 <= {pvar} && {pvar} < {bound} && 0 <= {lvar} && {lvar} < {block}"
        goals.append(f"({in_range} && ({_substitute(env.guard(a, ''), witness)})"
                     f" && {_substitute(f'{a.index} == {ptr} + ({addr})', witness)})")
        facts += [f"({in_range}) ==> ({_substitute(r, witness)})" for r in ctx.requires]
    lines = [head] + req + [f"  requires {c};" for c in env.side_hyps + facts]
    lines += ["{"] + decls + setup + [f"  assert {' || '.join(goals)};", "}"]
    return lines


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


def _deadlock(env, waits, releases, procedures, line_maps, labels, prior=(), aliases=()):
    """死锁检查：每个等待标志的 lane，都有一个排名更小的 lane 先把它等的地址置成能退出等待的值。

    排名是 程序号 * 块长 + lane 下标。对每个等待、每个候选置位，按置位地址的形式取一个见证
    lane（解"置位地址 == 等待地址"这个方程），证明：见证 lane 在范围内、确实执行那次置位、
    写的地址就是等待的地址（方程有整数解）、写的值能退出等待、排名更小；或者入口时标志的
    值已经能退出等待。

    有了这条，按排名做良基归纳：排名最小的 lane 不等待（或入口时标志已满足），每个等待的
    lane 等的都是一个已经能跑完的 lane，所以所有 lane 都能跑完，不存在死锁。逐 lane 过程里
    等待之后标志的值按"满足退出条件"处理（statements._stmt_while）。
    """
    ctx = env.ctx
    kernel, block = ctx.kernel, str(ctx.grid["__lane0"])
    # 入口时的内存：没有 barrier 的内核里就是 mem__old（规约的前条件读的是它）
    entry_decl = "" if "mem__old" in env.side_scalars else ", mem__old: [int]int"
    for k, w in enumerate(waits, 1):
        aw, bw, cw = _affine_offset(w.offset)
        name = f"{kernel.name}_wait_{k}"
        exit_on_entry = f"mem__old[{w.index}]" + (f" != {w.value}" if w.op == "==" else f" == {w.value}")
        decls, setup, candidates = [], [], []
        # alias: 声明了与本内核的哪些指针是同一块缓冲区（写成 <内核名>.<指针参数>）
        mine = f"{kernel.name}.{w.ptr}"
        alias_of = {pair[1] if pair[0] == mine else pair[0] for pair in aliases if mine in pair}
        for j, (a, form, _ordering) in enumerate(releases, 1):
            if a.ptr != w.ptr or not _releases_value(w, a):
                continue   # 不是这个标志，或者这个值退不出等待
            r0, r1, w_decls, w_setup, exact = flag_witness(f"r{k}_{j}", (aw, bw, cw), form)
            decls += [f"  {text}" for text in w_decls]
            setup += [f"  {text}" for text in w_setup]
            guard = _substitute(env.guard(a, ""), {"__pid0": r0, "__lane0": r1})
            in_range = f"0 <= {r0} && {r0} < n_programs0 && 0 <= {r1} && {r1} < {block}"
            rank = f"(({r0} * {block}) + {r1}) < ((__pid0 * {block}) + __lane0)"
            candidates.append(f"({exact} && {in_range} && ({guard}) && {rank})")
        for j, cand in enumerate(prior, 1):
            # 更早阶段的内核里的置位：那个内核整体先跑完，所以不要求排名。
            # 同一个文件里各内核的启动规模按同一组 n_programs 建模（启动规模不同时取较大的那个）
            if f"{cand['kernel']}.{cand['ptr']}" not in alias_of or not _releases_value(w, cand["access"]):
                continue
            r0, r1, w_decls, w_setup, exact = flag_witness(f"x{k}_{j}", (aw, bw, cw), cand["form"])
            decls += [f"  {text}" for text in w_decls]
            setup += [f"  {text}" for text in w_setup]
            guard = _substitute(cand["guard"], {"__pid0": r0, "__lane0": r1, cand["ptr"]: w.ptr})
            in_range = f"0 <= {r0} && {r0} < n_programs0 && 0 <= {r1} && {r1} < {cand['block']}"
            candidates.append(f"({exact} && {in_range} && ({guard}))")
        lines = [f"procedure {name}({env.side_scalars}{entry_decl}, __pid0: int, __lane0: int)",
                 f"  requires {env.ranges('')};"]
        lines += [f"  requires {c};" for c in env.side_hyps + env.lane_facts("")]
        lines += [f"  requires ({cond});" for cond in w.path]
        lines += ["{"] + decls + setup
        lines.append(f"  assert {' || '.join([exit_on_entry] + candidates)};")
        lines.append("}")
        text = "\n".join(lines)
        procedures.append((name, text))
        line_maps[name] = _all_lines(text, w.line)
        labels[name] = (f"死锁检查：第 {w.line} 行等待 {w.ptr} 的 lane 有一个排名更小的 lane 先把它等的"
                        f"地址置成能退出等待的值（没有就永远等不到）")


def _flag_init(env, waits, procedures, line_maps, labels):
    """用了 release: 的等待：入口时标志必须还在等待的状态（没被置位）。

    否则等待可能立即退出，release: 的前提（数据来自内核里那次置位）就落空了。入口时的值用
    requires: / assumes: 给（例如 requires: pid <= 0 or read(flag_ptr, pid - 1) == 0）。
    """
    ctx = env.ctx
    entry_decl = "" if "mem__old" in env.side_scalars else ", mem__old: [int]int"
    for k, w in enumerate(waits, 1):
        name = f"{ctx.kernel.name}_flaginit_{k}"
        held = f"mem__old[{w.index}]" + (f" == {w.value}" if w.op == "==" else f" != {w.value}")
        lines = [f"procedure {name}({env.side_scalars}{entry_decl}, __pid0: int, __lane0: int)",
                 f"  requires {env.ranges('')};"]
        lines += [f"  requires {c};" for c in env.side_hyps + env.lane_facts("")]
        lines += [f"  requires ({cond});" for cond in w.path]
        lines += [f"  ensures {held};", "{ }"]
        text = "\n".join(lines)
        procedures.append((name, text))
        line_maps[name] = _all_lines(text, w.line)
        labels[name] = (f"入口检查：第 {w.line} 行等待的标志在入口时还没被置位"
                        f"（否则等待可能立即退出，release: 的数据不来自内核里的置位）")


def _independence(env, procedures, line_maps, labels):
    """读写独立：其他 lane（可能走另一条路径、写到另一个指针）的写入不能命中本 lane 的读取。

    只比较图上无序的读写：同一个程序里隔着 barrier 的写入发生在读取之前，是有意的数据
    传递；不同程序的写入没有先后，要证地址不同。
    """
    kernel, grid_names = env.ctx.kernel, list(env.ctx.grid)
    for li, l in enumerate(env.inl_loads, 1):
        for k, a in enumerate(env.inl_stores, 1):
            if l.kind == "atomic" and a.kind == "atomic":
                continue
            if l.ptr in env.flags or a.ptr in env.flags:
                continue   # 标志指针：等待与置位由死锁检查覆盖
            if l.ptr in env.locks or a.ptr in env.locks or (l.cs and a.cs):
                continue   # 锁本身；或读写都在临界区里：互斥，有先后
            if getattr(l, "peer", None) != getattr(a, "peer", None):
                continue   # 不同 rank 的内存：地址相同也不冲突
            el, ea = env.graph.event_of(l), env.graph.event_of(a)
            scope = env.graph.conflict_scope(el, ea)
            if scope is None:
                continue
            differ = env.differ if scope == "lanes" else env.programs_differ
            name = f"{kernel.name}_indep_{li}_{k}"
            labels[name] = f"数据竞争检查（读–写）：{el} 与 {ea} {SCOPE_TEXT[scope]}无序，地址必须不同"
            lines = _head(env, name)
            lines.append(_unordered_note(el, ea, scope))
            lines += [f"  requires {c};" for c in env.side_hyps + env.lane_facts("_1")
                      + env.lane_facts("_2")]
            extra = ""
            if (id(a), id(l)) in env.ra:   # a 由置位方发布，l 在等待之后
                extra = " && " + _not_matched(env, *env.ra[(id(a), id(l))], rel="_2", wait="_1")
            elif (id(l), id(a)) in env.ra:
                extra = " && " + _not_matched(env, *env.ra[(id(l), id(a))], rel="_1", wait="_2")
            lines.append(f"  ensures (({differ}) && ({env.guard(l, '_1')})"
                         f" && ({env.guard(a, '_2')}){extra})"
                         f" ==> ({_rename(l.index, '_1', grid_names)}"
                         f" != {_rename(a.index, '_2', grid_names)});")
            lines.append("{ }")
            procedures.append((name, "\n".join(lines)))
            line_maps[name] = _all_lines("\n".join(lines), l.line)
