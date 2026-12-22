"""翻译与验证的入口：单个内核或多个内核、规约锁定核对、失败分类。

一个内核的翻译分几个阶段，各自在 context.py / side_conditions.py / atomic.py 里：
  1. kernel_context：读参数与规约行，翻译 size / assumes / requires / covers
  2. probe_grid：空跑一遍内核体，拿到网格变量
  3. _build_lane：逐 lane 过程
  4. _replay_paths + build_side_conditions：不重叠、覆盖性、读写独立
  5. _build_atomic（可选）：原子加的功能规约
  6. _build_notes：信任边界与未验证项
"""

import ast
import copy
import re
from dataclasses import dataclass
from types import SimpleNamespace
from ..speclock import SpecLockError, source_hash, triton_spec_hash
from ..vcgen import VC
from ..verify import Report, verify_source
from .atomic import _atomic_procedure, _check_atomic_functional, _is_atomic_balance
from .context import kernel_context, probe_grid
from .flags import _access_guard, check_flags, setup_release
from .locks import check_locks
from .model import OVERFLOW_RANGES, SUM_DECLS, TritonError, TritonProgram, f32_sum_decls
from .replay import _failed_assert
from .side_conditions import build_side_conditions
from .spec import parse_module_spec, parse_spec
from . import p2p
from .collectives import (check_collectives, facts as collective_facts,
                          written as collective_written)
from .concurrency import (Graph, lift_barrier_invariants, lifting_procedure, phase_decls,
                          phase_premises, phase_requires)
from .syntax import _all_lines, _func_name, _parse_expr, _path_decisions, _render, find_kernels
from .translator import Translator


@dataclass
class LaneProcedure:
    """逐 lane 过程及其翻译器。"""
    text: str
    line_map: dict             # 生成代码行号 -> 内核源码行号
    body: Translator
    functional: bool           # ensures 里用了 atomic_sum：功能规约放到顺序化的整核过程里
    ensures: list
    atomic_lines: set = None     # 原子加的读-改-写语句在生成代码里的行号
    lifted: list = None           # 每个 barrier 的不变式抬升信息（没有 barrier 时为 None）
    lifting: list = None          # 抬升过程：[(过程名, 文本, 对应的内核源码行号)]
    release_lifting: list = None  # release: 不变式的抬升过程，同上
    decls: str = ""               # 函数与未解释函数的声明（过程文本的前半）
    head: list = None             # 过程头到 "{" 为止的行
    tail: list = None             # "}" 及之后的行
    shift: int = 0                # 函数体第一行在过程文本里的行偏移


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
        if module_spec["collectives"]:
            raise TritonError("有 collective: 行时要用 launch: 声明每个 rank 上的启动顺序")
        if len(kernels) != 1:
            raise TritonError("需要恰好一个 @triton.jit 内核；多个内核时要在文件开头的 docstring 里"
                              "用 launch: 声明启动顺序")
        return _translate_kernel(kernels[0], parse_spec(ast.get_docstring(kernels[0])), overflow)
    listed = {name for phase in module_spec["launch"] for name in phase}
    unlisted = sorted(k.name for k in kernels if k.name not in listed)
    if unlisted:
        raise TritonError(f"launch: 没有声明这些内核的启动顺序：{', '.join(unlisted)}")
    ranks, collectives = module_spec["ranks"], module_spec["collectives"]
    check_collectives(module_spec)
    by_name = {k.name: k for k in kernels}
    # 紧挨在集合通信算子之前的内核：它的后条件要经算子传给之后的内核
    before_collective = {module_spec["launch"][i - 1][0] for i, phase in enumerate(module_spec["launch"])
                         if i and any(n in collectives for n in phase)}
    # prior：更早阶段的内核里的置位；earlier：更早阶段的集合通信算子
    programs, prior, earlier = {}, [], []
    for index, phase in enumerate(module_spec["launch"]):
        for name in phase:
            if name in collectives:
                if sum(1 for n in phase if n in collectives) > 1:
                    raise TritonError("一个阶段里至多一个集合通信算子")
                prev = [n for n in module_spec["launch"][index - 1] if n in programs] if index else []
                if len(prev) > 1:
                    raise TritonError(f"集合通信算子 {name} 之前的一个阶段里只能有一个内核（暂不支持）")
                for item in earlier:
                    item["shadowed"] |= set(collective_written(collectives[name]))
                pre = None
                if prev:      # 算子之前那个内核的后条件，经算子带给之后的内核
                    prog = programs[prev[0]]
                    pre = {"name": prev[0], "ensures_texts": prog.ensures_texts, "grid": prog.grid,
                           "params": [p for p, _ in prog.signature[prev[0]]], "dtypes": prog.spec["dtype"]}
                earlier.append({"name": name, "col": collectives[name], "pre": pre, "shadowed": set(),
                                "phase": index})
                continue
            kernel = by_name.get(name)
            if kernel is None:
                raise TritonError(f"launch: 引用了没有定义的内核或集合通信算子 {name}")
            # alias: 里与本内核的指针成对的那些指针是标志指针（别的内核在等它们）
            prefix = f"{name}."
            aliased = {item.split(".", 1)[1] for pair in module_spec["alias"] for item in pair
                       if item.startswith(prefix)}
            if module_spec["symmetric"] and p2p.uses_p2p(kernel):
                if collectives:
                    raise TritonError("P2P 内核（triton_dist.*）与集合通信算子暂不支持写在同一个文件里")
                if ranks is None:
                    raise TritonError("用了 triton_dist.* 的内核要在文件开头的 docstring 里写 ranks: <rank 数>")
                programs[name] = _translate_p2p(kernel, parse_spec(ast.get_docstring(kernel)), overflow,
                                                ranks, module_spec["symmetric"])
                continue
            programs[name] = _translate_kernel(kernel, parse_spec(ast.get_docstring(kernel)), overflow,
                                              prior, module_spec["alias"], aliased, ranks,
                                              [item for item in earlier if item["phase"] < index],
                                              carry=name in before_collective)
            prior += programs[name].releases
            for item in earlier:
                # 与算子同阶段的内核与它并发，不算"算子之后又写过"（它不能碰算子写入的缓冲区，见 _check_schedule）
                if item["phase"] < index:
                    item["shadowed"] |= programs[name].writes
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
        grids={k: v for prog in programs.values() for k, v in prog.grids.items()},
        atomic_lines={k: v for prog in programs.values() for k, v in prog.atomic_lines.items()},
        labels={k: v for prog in programs.values() for k, v in prog.labels.items()},
        graphs={k: v for prog in programs.values() for k, v in prog.graphs.items()},
        signature={name: programs[name].signature[name] for name in programs},
    )


def translate_kernels(source: str, overflow: str = None):
    """逐个翻译文件里的每个内核，不检查 launch: 声明。返回 ({内核名: TritonProgram}, 模块规约)。

    具体执行（schedule.py）用它拿到每个内核的逐 lane 过程：并发启动的内核之间即使有
    缓冲区冲突（translate_triton 会拒绝），也照样可以按调度顺序重放。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise TritonError(f"内核源码语法错误：第 {e.lineno} 行 {e.msg}")
    kernels = find_kernels(tree)
    module_spec = parse_module_spec(ast.get_docstring(tree))
    programs = {k.name: _translate_kernel(k, parse_spec(ast.get_docstring(k)), overflow)
                for k in kernels}
    return programs, module_spec


def _check_schedule(programs: dict, module_spec: dict) -> list:
    """并发阶段里的内核：一方写的缓冲区不能是另一方读或写的缓冲区，除非声明了不重叠。

    阶段里也可以是集合通信算子：每个 rank 都调用它。同一阶段里的内核与它在不同的流上并发，
    不能访问算子写入的缓冲区（只读算子只读的缓冲区可以）。
    """
    collectives = module_spec["collectives"]
    seen, used = set(), set()
    for phase in module_spec["launch"]:
        for name in phase:
            if name in collectives:
                used.add(name)
            elif name not in programs:
                raise TritonError(f"launch: 引用了没有定义的内核或集合通信算子 {name}")
            elif name in seen:
                raise TritonError(f"launch: 内核 {name} 出现了多次")
            else:
                seen.add(name)
    missing = set(programs) - seen
    if missing:
        raise TritonError(f"launch: 没有声明这些内核的启动顺序：{', '.join(sorted(missing))}")
    unused = sorted(set(collectives) - used)
    if unused:
        raise TritonError(f"collective: 声明的 {', '.join(unused)} 没有出现在 launch: 里")
    notes = []
    for phase in module_spec["launch"]:
        for name in phase:
            if name in collectives:
                col = collectives[name]
                notes.append(f"集合通信 {name}（{col['kind']}({', '.join(col['args'])})，rank 数 1 到 "
                             f"{module_spec['ranks']}）：每个 rank 按 launch: 跑同样的序列并调用它。算子之后，"
                             f"缓冲区在每个 rank 上等于各 rank 算子前的值按契约归约——这是 NCCL 的契约，"
                             f"实现本身不在验证范围内；算子之前那个内核的 ensures 对每个 rank 都成立，"
                             f"经算子带给之后的内核。")
    for phase in module_spec["launch"]:
        for cname in (n for n in phase if n in collectives):
            col = collectives[cname]
            alongside = [n for n in phase if n in programs]
            for k in alongside:
                for buf in collective_written(col):
                    if buf in programs[k].reads | programs[k].writes:
                        raise TritonError(f"与集合通信 {cname} 并发的内核 {k} 访问了它写入的缓冲区 {buf}："
                                          f"算子与内核在不同流上并发执行，内核不能读写算子正在写的缓冲区"
                                          f"（把 {k} 放到另一个阶段，或让它读写别的缓冲区）")
            if alongside:
                notes.append(f"阶段 {' '.join(phase)}：内核 {'、'.join(alongside)} 与集合通信 {cname} 并发"
                             f"（不同的流）；内核不读写算子写入的缓冲区。")
    for key in ("disjoint", "alias"):
        for pair in module_spec[key]:
            for item in pair:
                kernel, _, ptr = item.partition(".")
                if kernel not in programs or ptr not in programs[kernel].reads | programs[kernel].writes:
                    raise TritonError(f"{key}: {item} 不是某个内核访问过的指针参数")
    declared = {frozenset(pair) for pair in module_spec["disjoint"]}
    concurrent = [phase for phase in module_spec["launch"] if len(phase) > 1]
    for phase in concurrent:
        for i, a in enumerate(phase):
            for b in phase[i + 1:]:
                if a not in programs or b not in programs:
                    continue      # 算子与内核的并发已经在上面查过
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
        return notes + [f"并发阶段 {'、'.join(' '.join(phase) for phase in concurrent)} 里的内核读写不同的缓冲区"
                        f"（按 disjoint: 声明的区间不重叠）。"]
    if collectives:
        return notes + ["每个 rank 按 launch: 声明的顺序依次启动；各 rank 的内存互不可见，"
                        "跨 rank 的先后只来自集合通信算子。"]
    return notes + ["所有内核按 launch: 声明的顺序依次启动，不存在内核之间的竞争。"]


def _prepare_kernel(kernel, spec: dict, overflow: str = None, flag_ptrs=(), ranks=None, earlier=(),
                    rank=None, peers=None, symmetric=()):
    """翻译一个内核的第一阶段：逐 lane 过程与内联重放（还没有旁条件）。"""
    if ranks is None and any("n_ranks" in text for key in ("ensures", "requires", "assumes")
                             for text in spec[key]):
        raise TritonError("规约里的 n_ranks 需要在文件开头的 docstring 里写 ranks: <rank 数上界>")
    ctx = kernel_context(kernel, spec, overflow, rank=rank, peers=peers, symmetric=symmetric)
    probe = probe_grid(ctx)
    inl_paths = _replay_paths(ctx)
    waits, releases = check_flags(ctx, inl_paths, flag_ptrs)
    check_locks(ctx, inl_paths)
    entry = None
    if earlier:
        reads = {a.ptr for a in probe.accesses if a.kind in ("load", "atomic")}
        entry = collective_facts(ctx, ranks, earlier, reads)
    # P2P 内核的 release: 跨 rank 处理（p2p.finish），不走单内核的那一套
    post = None if peers is not None else (lambda body: setup_release(ctx, body, waits, releases))
    lane, stores = _build_lane(ctx, probe, post=post, ranks=ranks, entry=entry)
    graph = Graph.build(inl_paths, spec["barrier"])
    return SimpleNamespace(kernel=kernel, spec=spec, ctx=ctx, inl_paths=inl_paths, waits=waits,
                           releases=releases, lane=lane, stores=stores, graph=graph)


def _assemble_kernel(prep, prior_releases=(), aliases=(), carry=False, flags=True, extra=None) -> TritonProgram:
    """翻译一个内核的第二阶段：旁条件、备注与 TritonProgram。

    flags=False 时不生成单内核的标志检查（P2P 内核的跨 rank 部分在 extra 里）；extra 是 p2p.finish
    给这个实例的附加过程、标签与备注。
    """
    kernel, spec, ctx, lane = prep.kernel, prep.spec, prep.ctx, prep.lane
    inl_paths, waits, releases, stores, graph = (prep.inl_paths, prep.waits, prep.releases,
                                                 prep.stores, prep.graph)
    lane_name = f"{kernel.name}_lane"
    carry_texts = []
    if carry:      # 之后紧跟着集合通信算子：后条件里的局部变量换成它们的定义式（网格变量），才能带给下一个内核
        for text in spec["ensures"]:
            try:
                carry_texts.append(lane.body.invariant(text, views=False))
            except TritonError as e:
                raise TritonError(f"{kernel.name} 的后条件无法带到集合通信算子之后（{e}）；"
                                  f"后条件只能用参数、网格变量和 read(...) 来写")
    procedures = [(lane_name, lane.text)]
    line_maps = {lane_name: lane.line_map}
    if lane.functional:
        atomic_name, atomic_text, atomic_line = _build_atomic(ctx, lane, inl_paths)
        procedures.append((atomic_name, atomic_text))
        line_maps[atomic_name] = _all_lines(atomic_text, atomic_line)
    if flags:
        side_procedures, side_lines, labels = build_side_conditions(ctx, inl_paths, graph, lane.lifted,
                                                                   waits, releases, prior_releases, aliases)
    else:
        side_procedures, side_lines, labels = build_side_conditions(ctx, inl_paths, graph, lane.lifted)
    procedures += side_procedures
    line_maps.update(side_lines)
    for name, text, line in lane.lifting or []:
        procedures.append((name, text))
        line_maps[name] = _all_lines(text, line)
        labels[name] = "barrier 不变式的抬升：见证 lane 的逐 lane 结论推出本程序 tile 里每个地址都成立"
    for name, text, line in lane.release_lifting or []:
        procedures.append((name, text))
        line_maps[name] = _all_lines(text, line)
        labels[name] = "release 不变式的抬升：见证 lane 在置位处的逐 lane 结论推出它写的每个地址上成立"
    for name, text, line in (extra or {}).get("procedures", ()):
        procedures.append((name, text))
        line_maps[name] = _all_lines(text, line)
    labels.update((extra or {}).get("labels", {}))
    inl_stores = [a for path in inl_paths for a in path.accesses if a.kind in ("store", "atomic")]
    inl_loads = [a for path in inl_paths for a in path.accesses if a.kind in ("load", "atomic")]
    notes = _build_notes(ctx, lane.body, inl_stores, inl_loads, lane.functional)
    pairs = graph.race_obligations()
    notes.insert(0, f"数据竞争分析：先后顺序图有 {len(graph.events)} 个访存节点、{len(graph.edges)} 条边"
                    f"（程序顺序与 block 级同步）；图上无序的冲突访问对 {len(pairs)} 对，逐对生成"
                    f"地址互不相同的证明义务；同种原子操作之间的命中不算冲突。"
                    + ("标志指针的访问不在其中。" if lane.body.flag_ptrs else ""))
    if waits and flags:
        notes.append("自旋等待（while tl.load(标志) == 常量: pass）：死锁检查证明每个等待标志的 lane 都有"
                     "一个排名更小的 lane 先把它等的地址置成能退出等待的值（或由更早阶段的内核置位），"
                     "所以不存在死锁；标志指针的访问不参与地址互不相同的旁条件。"
                     + ("通过标志传递的数据由 release: 行给出。" if spec["release"] else
                        "通过标志传递的数据不在验证范围内：等待之后读别的 lane 写过的地址，仍按与它无序处理。"))
    notes += (extra or {}).get("notes", ())
    store_line = stores[0].line if stores else 0
    return TritonProgram(kernel.name, procedures, notes, spec, lines=line_maps, trace=lane.body.trace,
                         store_line=store_line, overflow=ctx.overflow,
                         reads={a.ptr for a in lane.body.accesses if a.kind in ("load", "atomic")}
                         | lane.body.flag_ptrs,
                         writes={a.ptr for a in lane.body.accesses if a.kind in ("store", "atomic")},
                         traces={lane_name: lane.body.trace}, store_lines={lane_name: store_line},
                         overflows={lane_name: ctx.overflow}, grids={lane_name: dict(ctx.grid)},
                         atomic_lines={lane_name: lane.atomic_lines or set()},
                         labels=labels, atomic_reads={lane_name: list(lane.body.atomic_reads)},
                         releases=[{"kernel": kernel.name, "ptr": a.ptr, "access": a, "form": form,
                                    "block": str(ctx.grid["__lane0"]), "guard": _access_guard(ctx, a)}
                                   for a, form, _ordering in releases] if flags else [],
                         graphs={kernel.name: graph}, ensures_texts=carry_texts, grid=dict(ctx.grid),
                         signature={kernel.name: [[p, "ptr" if p in ctx.pointers else
                                                  "constexpr" if p in ctx.consts else "scalar"]
                                                 for p in ctx.params]})


def _translate_kernel(kernel, spec: dict, overflow: str = None, prior_releases=(), aliases=(),
                      flag_ptrs=(), ranks=None, earlier=(), carry=False) -> TritonProgram:
    """翻译一个内核：逐 lane 过程 + 旁条件（+ 原子加的顺序化过程），以及备注。"""
    prep = _prepare_kernel(kernel, spec, overflow, flag_ptrs, ranks, earlier)
    return _assemble_kernel(prep, prior_releases, aliases, carry)


def _translate_p2p(kernel, spec: dict, overflow: str, ranks: int, symmetric) -> TritonProgram:
    """用了 triton_dist.* 的内核：按 rank 各翻译一份，再做跨 rank 的部分（p2p.finish）。"""
    preps = []
    for r in range(ranks):
        inst = copy.copy(kernel)
        inst.name = f"{kernel.name}_r{r}"
        preps.append(_prepare_kernel(inst, spec, overflow, rank=r, peers=ranks, symmetric=symmetric))
    extras = p2p.finish(preps, ranks, spec)
    progs = []
    for prep, extra in zip(preps, extras):
        _relane(prep.lane)
        progs.append(_assemble_kernel(prep, flags=False, extra=extra))
    merge = lambda key: {k: v for prog in progs for k, v in getattr(prog, key).items()}
    union = lambda key: set().union(*(getattr(prog, key) for prog in progs))
    first = progs[0]
    return TritonProgram(kernel.name, [item for prog in progs for item in prog.procedures], first.notes,
                         spec, lines=merge("lines"), trace=first.trace, store_line=first.store_line,
                         overflow=first.overflow, reads=union("reads"), writes=union("writes"),
                         traces=merge("traces"), store_lines=merge("store_lines"), overflows=merge("overflows"),
                         grids=merge("grids"), atomic_lines=merge("atomic_lines"),
                         signature={kernel.name: next(iter(first.signature.values()))},
                         graphs=merge("graphs"), labels=merge("labels"), atomic_reads=merge("atomic_reads"),
                         releases=[], ensures_texts=first.ensures_texts, grid=first.grid)


def _build_lane(ctx, probe, post=None, ranks=None, entry=None):
    """逐 lane 过程：翻译内核体、检查 ensures、拼出过程文本。返回 (LaneProcedure, 写入列表)。

    post 在拼过程之前对翻译器做一次补充（release: 的断言与等待之后的前提）。
    entry 是更早的集合通信算子带来的入口事实（collectives.facts）：幽灵参数 __pre 等加进过程
    参数，契约与前一个内核的后条件作为 assume 放在过程体开头。
    """
    kernel, spec = ctx.kernel, ctx.spec
    # 只读视图：ensures 里读"没被写、且与所有被写指针声明了不重叠"的指针时，读写之前的内存
    # （f32 指针总是这样读；int 指针只在用 sum(p, a, b) 时这样读）。视图与内存相等这件事
    # 也要进循环不变式，所以先用空跑的结果把视图定下来。
    probe_written = {a.ptr for a in probe.accesses if a.kind in ("store", "atomic")}
    probe_views = {p for p in ctx.pointers if ctx.viewable(p, probe_written, probe.sum_ptrs)}
    segmented = ctx.segmented
    pre_texts = [f"0 <= {v} && {v} < {ctx.grid[v]}" for v in ctx.grid]
    if segmented:
        pre_texts += ctx.requires + ctx.assumes
    else:
        pre_texts += ctx.fresh + ctx.view_facts(probe_views) + ctx.requires + ctx.assumes
    loops = [n for n in ast.walk(kernel) if isinstance(n, ast.For)]
    body = Translator(ctx.pointers, ctx.consts, ctx.sizes, two_d=ctx.two_d,
                      overflow=OVERFLOW_RANGES.get(ctx.overflow),
                      float_check=(ctx.overflow == "f32"),
                      invariants=spec["invariant"], single_loop=len(loops) <= 1,
                      preconditions=pre_texts, disjoint_facts=ctx.disjoint_facts, dtypes=ctx.dtypes,
                      segmented=segmented, barrier_specs=spec["barrier"],
                      barrier_ids=ctx.barrier_ids, locks=ctx.locks,
                      rank=ctx.rank, peers=ctx.peers, symmetric=ctx.symmetric)
    body.setup(ctx.params)
    body.lock_protected = ctx.lock_protected
    if spec["lock_invariant"]:
        # 不变式只提参数、常量、网格变量和受保护的内存（读当前内存图，不走只读视图）
        body.lock_invariant = body.invariant(spec["lock_invariant"], state=({}, set(), set()),
                                            views=False)
    if segmented:
        body.view_ptrs = probe_views      # barrier: 不变式在翻译内核体的过程中就要用到
    for stmt in kernel.body:
        body.stmt(stmt)
    ctx.segments = body.max_seg + 1       # 内存图的张数：分支、循环里临时用的图也算
    stores = [a for a in body.accesses if a.kind in ("store", "atomic")]
    atomic_ptrs = {a.ptr for a in body.accesses if a.kind == "atomic"}
    written = {a.ptr for a in stores}
    functional = _setup_atomic(ctx, body, atomic_ptrs)
    body.view_ptrs = {p for p in ctx.pointers if ctx.viewable(p, written, body.sum_ptrs)}
    _check_ensures(ctx, body, atomic_ptrs, functional)
    body.spec_mode = True
    ensures = [body.boolean(_parse_expr(text)) for text in spec["ensures"]]
    body.spec_mode = False
    release_lifting = post(body) if post else []

    grid_names = list(ctx.grid)
    bound_params = ["n_programs0", "n_programs1"]   # 两个轴的启动程序数总是声明，规约里可以直接引用
    decl = [ctx.scalar_decl(p) for p in ctx.scalars]
    decl += [f"{p}: int" for p in grid_names + bound_params]
    pre = [f"0 <= {v} && {v} < {ctx.grid[v]}" for v in grid_names]
    lifted, lifting = None, []
    if not segmented:
        frames = [body.frame(a) for a in stores if a.mask is not None]
        decl += ["mem: [int]int", "mem__old: [int]int"]
        if ctx.floats:
            decl += ["memf: [int]f32", "memf__old: [int]f32"]
        if any(ctx.dtypes.get(p) == "f32" for p in body.view_ptrs):
            decl += ["memf_r: [int]f32"]
        if any(ctx.dtypes.get(p) != "f32" for p in body.view_ptrs):
            decl += ["mem_r: [int]int"]
        pre += ctx.fresh + ctx.view_facts(body.view_ptrs) + ctx.requires + ctx.assumes
        pre += ctx.disjoint_facts
    else:
        # 各阶段的内存图与阶段之间的事实都由并发层给出（concurrency.py）
        decl += phase_decls(ctx, body.view_ptrs)
        pre += ctx.requires + ctx.assumes + ctx.disjoint_facts
        pre += phase_requires(ctx, body.view_ptrs)
        lifted = lift_barrier_invariants(ctx, body)
        # 下一段的前提放在 barrier 之后（assume）：上一段结束时，同一个程序的所有 lane 写完的
        # 内存满足抬升后的不变式，没被任何 lane 写过的指针与入口时相同。放在过程的前条件里也
        # 说得通，但那样前面的段出反例时求解器还得给这些量词找模型；放在 barrier 之后，前面的
        # 段的反例不受影响
        # 每个 barrier 之后放它后面那张图开始时的前提（从后往前插，前面的下标不受影响）
        for info in sorted(lifted, key=lambda i: body.barrier_positions[i["barrier"]],
                           reverse=True):
            j = info["barrier"]
            facts = phase_premises(ctx, info, written, body.barrier_segs[j] + 1)
            pos = body.barrier_positions[j]
            body.stmts[pos:pos] = [(f"assume {text};", body.barrier_lines[j]) for text in facts]
        frames = [body.frame(a) for a in stores
                  if a.seg == body.seg and a.mask is not None and id(a) in body.top_stores]
        lifting = [(name, text, body.barrier_lines[info["barrier"]])
                   for info in lifted if info["ptrs"]
                   for name, text in [lifting_procedure(ctx, info)]]
    if ctx.peers is not None:  # P2P：本 rank 之外每个 rank 的内存各是一张图
        if segmented:
            raise TritonError("P2P（symmetric:）暂不支持与 tl.debug_barrier 同用")
        for j in range(ctx.peers):
            if j != ctx.rank:
                decl += [f"__peer{j}: [int]int", f"__peer{j}__old: [int]int"]
                pre += [f"__peer{j} == __peer{j}__old"]
                if ctx.floats:
                    decl += [f"__peerf{j}: [int]f32", f"__peerf{j}__old: [int]f32"]
                    pre += [f"__peerf{j} == __peerf{j}__old"]
    if ranks is not None:      # 模块里有 ranks:：每个内核的过程都带上 rank 数（规约里可以引用 n_ranks）
        decl += ["n_ranks: int"]
        pre += [f"1 <= n_ranks && n_ranks <= {ranks}"]
    if entry:
        if segmented:
            raise TritonError("集合通信算子暂不支持与 tl.debug_barrier 同用")
        decl += ["__pre: [int][int]int"]
        if entry["pref"]:
            decl += ["__pref: [int][int]f32"]
        if entry["rank"]:
            decl += ["__rank: int"]
            pre += ["0 <= __rank && __rank < n_ranks"]
        for text in reversed(entry["assumes"]):
            body.stmts.insert(0, (f"assume {text};", 0))
    main = [f"procedure {kernel.name}_lane({', '.join(decl)})"]
    main += [f"  requires {c};" for c in pre]
    main += [f"  ensures {c};" for c in ([] if functional else ensures) + frames]
    main.append("{")
    body_text, body_lines = _render(body.stmts)
    main.append(body_text)
    main.append("}")
    # main 此时是 [过程头, 规约…, "{", 函数体, "}"]，函数体第一行的行号是 len(main) - 2；
    # 前面还有 tl.sum 用到的未解释函数声明和 f32 求和的公理（assume）时再往后挪
    decls, sum_assumes = "", []
    for ty in sorted(body.used_sums):
        if ty == "f32":
            text, assumes = f32_sum_decls(_f32_sum_arrays(main))
            decls += text
            sum_assumes += assumes
        else:
            decls += SUM_DECLS[ty]
    if sum_assumes:      # 公理写成过程体开头的 assume：内存图是过程参数，axiom 里引用不到
        block = "\n".join(f"  {line}" for text in sum_assumes for line in text.splitlines())
        main.insert(-2, block)
    decls += "".join(f"function __f_{name}(x: f32): f32;\n" for name in sorted(body.used_math))
    decls += "".join(f"function {fn}(i: int, j: int): {ty};\n" for fn, ty in sorted(body.used_dots.items()))
    decls += "".join(f"function {fn}({', '.join(f'i{k}: int' for k in range(arity))}): {ty};\n"
                     for fn, (ty, arity) in sorted(body.used_tile_fns.items()))
    shift = decls.count("\n") + 1 if decls else 0
    if sum_assumes:
        shift += block.count("\n") + 1
    line_map = {n + len(main) - 2 + shift: src for n, src in body_lines.items()}
    # 原子加的读-改-写在生成代码里的行号：具体执行时这些访存不能被别的 lane 插进来
    offset = len(main) - 2 + shift
    atomic_lines = set()
    for k in body.atomic_stmts:
        relative = sum(text.count("\n") + 1 for text, _ in body.stmts[:k]) + 1
        atomic_lines.add(relative + offset)
    lane = LaneProcedure(decls + "\n".join(main), line_map, body, functional, ensures,
                         atomic_lines, lifted, lifting, release_lifting, decls, main[:-2], main[-1:], shift)
    return lane, stores


def _relane(lane):
    """逐 lane 过程拼好之后又往函数体里插了语句（P2P 的断言与假设）：重新拼出文本与行号映射。"""
    body_text, body_lines = _render(lane.body.stmts)
    main = lane.head + [body_text] + lane.tail
    lane.text = lane.decls + "\n".join(main)
    lane.line_map = {n + len(main) - 2 + lane.shift: src for n, src in body_lines.items()}


def _f32_sum_arrays(lines):
    """生成的代码里 __sumf / __sumf1 的第一个参数（内存图名字）。

    都是简单名字就返回这些名字；有一个不是（比如带 store 的表达式）就返回 None，公理退回通用形式。
    """
    names = set()
    text = "\n".join(lines)
    for m in re.finditer(r"\b__sumf1?\(", text):
        depth, j = 1, m.end()
        while depth and j < len(text):
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            j += 1
        inner, depth, arg = text[m.end():j - 1], 0, ""
        for ch in inner:
            if ch == "," and depth == 0:
                break
            depth += {"(": 1, ")": -1}.get(ch, 0)
            arg += ch
        arg = arg.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", arg):
            return None
        names.add(arg)
    return names or None


def _setup_atomic(ctx, body, atomic_ptrs) -> bool:
    """ensures 里用 atomic_sum(p, i) 时，功能规约放到顺序化的整核过程里证明（见 atomic.py）。"""
    functional = any("atomic_sum(" in text for text in ctx.spec["ensures"])
    if not functional:
        return False
    if ctx.segmented:
        raise TritonError("带 tl.debug_barrier 的内核暂不支持 atomic_sum 功能规约"
                          "（原子加只做内存安全与数据竞争检查）")
    _check_atomic_functional(ctx.kernel, body, ctx.dtypes, ctx.sizes, ctx.declared, ctx.grid)
    for text in ctx.spec["ensures"]:
        if "atomic_sum(" in text and not _is_atomic_balance(text, next(iter(atomic_ptrs))):
            raise TritonError("atomic_sum(p, i) 目前只能写成 read(p, i) == old_read(p, i)"
                              " + atomic_sum(p, i)：它说明每个地址的最终值等于旧值加上命中它的贡献之和")
    body.atomic_ptrs = set(atomic_ptrs)
    body.atomic_total = f"(n_programs0 * {ctx.grid['__lane0']})"
    return True


def _check_ensures(ctx, body, atomic_ptrs, functional):
    """ensures 里不能出现原子写入指针的内容（除非用 atomic_sum 给功能规约）和原子操作的返回值。"""
    for text in ctx.spec["ensures"]:
        for node in ast.walk(_parse_expr(text)):
            if isinstance(node, ast.Call) and _func_name(node.func) in ("read", "old_read") \
                    and isinstance(node.args[0], ast.Name) and node.args[0].id in atomic_ptrs \
                    and not functional:
                raise TritonError(f"指针 {node.args[0].id} 被原子操作写入，最终内容取决于"
                                  f"调度顺序，不能出现在 ensures 里（用 atomic_sum 给出功能规约）")
            if isinstance(node, ast.Name) and node.id in body.tainted:
                raise TritonError("原子操作的返回值取决于调度顺序，不能出现在 ensures 里")
            if isinstance(node, ast.Call) and _func_name(node.func) in ("read", "old_read", "sum") \
                    and isinstance(node.args[0], ast.Name) and node.args[0].id in ctx.lock_protected:
                raise TritonError(f"指针 {node.args[0].id} 受锁保护，最终内容由临界区决定，"
                                  f"不能出现在 ensures 里（它在 lock_invariant: 里）")


def _replay_paths(ctx) -> list:
    """按分支组合逐条路径在内联模式下重放内核体，拿到只含参数和网格变量的地址表达式。"""
    paths = []
    for decisions in _path_decisions(ctx.kernel.body):
        path = Translator(ctx.pointers, ctx.consts, ctx.sizes, inline=True, two_d=ctx.two_d,
                          decisions=decisions, dtypes=ctx.dtypes, segmented=ctx.segmented,
                          barrier_ids=ctx.barrier_ids, locks=ctx.locks,
                          rank=ctx.rank, peers=ctx.peers, symmetric=ctx.symmetric)
        path.setup(ctx.params)
        for stmt in ctx.kernel.body:
            path.stmt(stmt)
        paths.append(path)
    return paths


def _build_atomic(ctx, lane, inl_paths):
    """原子加的顺序化整核过程，返回 (过程名, 文本, 对应的内核源码行号)。"""
    atomics = [a for a in lane.body.accesses if a.kind == "atomic"]
    # 顺序化的整核过程里，原子操作返回的旧值就是当时内存里的值（这里按固定顺序逐个 lane 执行）
    concrete = {tmp: f"{tmp} := {mem}[{index}];" for tmp, mem, index in lane.body.atomic_reads}
    stmts = [(re.sub(r"\bhavoc (\w+);", lambda m: concrete.get(m.group(1), m.group(0)), text), src)
             for text, src in lane.body.stmts]
    body_text, _ = _render(stmts)
    text = _atomic_procedure(ctx.kernel.name, ctx.scalars, ctx.scalar_decl, ctx.dtypes, ctx.sizes,
                             ctx.grid, ctx.assumes, ctx.disjoint_facts, ctx.requires, lane.ensures,
                             body_text, inl_paths, next(iter({a.ptr for a in atomics})))
    return f"{ctx.kernel.name}_atomic", text, atomics[0].line


def _build_notes(ctx, body, inl_stores, inl_loads, functional) -> list:
    """信任边界与未验证项：每一条都对应验证器没有证明的东西。"""
    spec, grid, sizes, overflow = ctx.spec, ctx.grid, ctx.sizes, ctx.overflow
    grid_names = list(grid)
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
    if ctx.two_d:
        notes.append("二维内核的步长用 const: 固定；符号步长下不重叠与覆盖性是非线性约束，"
                     "SMT 求解器无法判定。")
    if functional:
        notes.append("atomic_sum(p, i) 表示内核里所有命中 p + i 的 tl.atomic_add 的贡献之和。功能规约按顺序化验证："
                     "把 (pid, lane) 按固定顺序逐个执行一遍读-改-写，证明每个地址的最终值等于旧值"
                     "加上这些贡献之和、没有改到别处（int 加法可交换，与实际执行顺序无关）；"
                     "贡献的地址和值取自内核的原子加语句，规约本身不对它们另提要求；"
                     "原子操作返回的旧值按无约束变量处理，规约必须对所有可能的旧值成立。")
    elif any(a.kind == "atomic" for a in inl_stores):
        ops = "、".join(sorted({f"tl.atomic_{a.op}" for a in inl_stores if a.kind == "atomic"}))
        notes.append(f"{ops} 只验证内存安全：越界，以及与非原子读写之间没有冲突；同种原子操作之间允许"
                     f"命中同一个地址（可交换），不同种的原子操作之间要证地址不同；原子写入的指针的"
                     f"最终内容不在验证范围内，原子操作返回的旧值按无约束变量处理。")
    if overflow == "f32":
        notes.append("溢出检查按 f32 进行：每个浮点运算的结果都必须是有限值"
                     "（不能溢出成无穷，也不能是 NaN）。")
    elif overflow:
        notes.append(f"溢出检查按 {overflow} 范围进行：每个算术运算的结果都必须在范围内，"
                     f"保证机器上的回绕值与这里的数学整数一致。")
    if ctx.floats:
        notes.append("f32 指针按 IEEE 754 单精度建模：+ - * / 就近舍入，比较遇 NaN 为假；"
                     "tl.maximum / tl.minimum 按 maxNum / minNum（只有一个操作数是 NaN 时返回另一个）。")
    if body.used_sums:
        notes.append("sum(p, a, b) 表示 p[a] + … + p[b-1]，按 lane 从小到大依次相加；"
                     "tl.sum 的输入 tile 在地址里必须步长为 1。f32 指针也可以：加法按未解释函数建模"
                     "（只固定求和的顺序，不推理舍入），结果要用 samebits 比较。")
    if body.used_math:
        notes.append("tl.exp / tl.log / tl.sqrt 等数学函数按未解释函数建模（没有公理）："
                     "只验证内存安全、竞争与覆盖性，不断言这些函数结果的数值，也不检查它们的结果是否有限。")
    if body.used_dots:
        if body.dot_tf32:
            notes.insert(0, "tl.dot 没有关掉 TF32（allow_tf32 默认是 True）：Triton 的张量核按 10 位尾数相乘，"
                            "K 大时结果与 float32 参考实现逐元素比较会超出常见容差（如 1e-2）。"
                            "要与 float32 参考对齐，写 tl.dot(a, b, acc, allow_tf32=False)。"
                            "验证器把 tl.dot 按未解释函数建模，查不出这类精度偏差。")
        notes.append("tl.dot 的结果按未解释函数建模：张量核的累加顺序与舍入由硬件决定，"
                     "模型不断言数值，只验证内存安全、竞争与覆盖性。")
    if body.used_tile_fns:
        notes.append("tl.cumsum / tl.sort / tl.flip 的结果按未解释函数建模（每个调用点一个）："
                     "模型不断言数值，只验证内存安全、竞争与覆盖性。")
    if ctx.locks:
        notes.append("locks: 声明的锁由人保证互斥（同一时刻至多一个 lane 持有）；验证器检查的是用法："
                     "获取和释放成对出现在同一块里、临界区里不再等待、锁指针只用于获取和释放。"
                     "临界区里的访存之间有序，不要求地址互不相同；临界区里读别的 lane 写的数据不在验证范围内。")
    if spec["lock_invariant"]:
        notes.append("lock_invariant: 行是锁保护的数据的不变式。入口时它成立（与 locks: 的互斥一样由人保证）；"
                     "每次获取锁时受保护的数据换成任意满足它的状态，释放锁之前断言它，所以每个临界区都"
                     "是从任意满足不变式的状态出发验证的。不变式里 read 的指针只能在临界区里访问，"
                     "也不能出现在 ensures 里。只认对单个临界区成立的不变式"
                     "（计数器的上界这类要靠逐 lane 的辅助变量）。")
    if spec["release"]:
        notes.append("release: 行按 release/acquire 语义建模：置位是 tl.atomic_xchg(..., sem=\"release\")、"
                     "等待是带 sem=\"acquire\" 的原子读，置位之前的写入对等待之后的读取可见。")
    if ctx.segmented:
        notes.append("tl.debug_barrier 把内核切成几段：每段各用一张内存图，旁条件只比较同一段内的访存；"
                     "barrier: 行是这一段结束时逐 lane 的结论，验证器把它抬升成对覆盖范围内所有地址"
                     "都成立的内存事实交给下一段（不变式里读的是本 lane 自己写的地址）。barrier 可以"
                     "出现在内核体顶层、与 lane 无关的 if 分支里、循环次数与 lane 无关的循环里："
                     "同一个程序的所有 lane 走过的 barrier 序列相同。")
    notes.append("Triton 编译器与本前端的语义模型之间是独立信任边界：这里验证的是模型，不是编译后的 PTX。")
    for ptr in ctx.pointers:
        if ptr not in sizes:
            notes.append(f"指针 {ptr} 没有声明 size:，其访存越界检查被跳过。")
    return notes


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
    spec_version = triton_spec_hash(program.spec, program.signature)
    if lock is not None and lock != spec_version:
        raise SpecLockError(f"规约已被修改：lock 记录 {lock}，当前 {spec_version}")
    results = []
    warnings = []
    for name, bpl in program.procedures:
        report = verify_source(bpl, timeout_ms)
        mapping = program.lines.get(name, {})
        warnings += [{"kind": w["kind"], "description": f"[{name}] {w['description']}",
                      "line": mapping.get(w["line"], 0)} for w in report.warnings]
        for r in report.results:
            # 行号换回内核源码；逐 lane 过程失败时再定位到具体是哪条访存断言不成立
            kind, desc = r.vc.kind, f"[{name}] {program.labels.get(name, r.vc.description)}"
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
                    elif label == "barrier":
                        kind = "assert"
                        desc = f"[{name}] barrier: 不变式不成立：这一段结束时本 lane 写的地址不满足它"
                    elif label == "锁不变式":
                        kind = "assert"
                        desc = f"[{name}] 锁不变式不成立：第 {src} 行释放锁之前 lock_invariant: 不成立"
                    else:
                        kind = "assert"
                        desc = f"[{name}] 访存越界：{label} 的下标不在 size 声明的范围内"
                    line = src
            r.vc = VC(kind, desc, r.vc.formula, line)
            results.append(r)
    return Report(results, spec_version, source_hash(source),
                  spec_locked=lock is not None,
                  spec_matches_lock=True if lock is not None else None, warnings=warnings), program
