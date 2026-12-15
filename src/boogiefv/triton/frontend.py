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
from dataclasses import dataclass
from ..speclock import SpecLockError, source_hash, triton_spec_hash
from ..vcgen import VC
from ..verify import Report, verify_source
from .atomic import _atomic_procedure, _check_atomic_functional, _is_atomic_balance
from .context import kernel_context, probe_grid
from .model import OVERFLOW_RANGES, SUM_DECLS, TritonError, TritonProgram
from .replay import _failed_assert
from .side_conditions import build_side_conditions
from .spec import parse_module_spec, parse_spec
from .syntax import (_all_lines, _func_name, _parse_expr, _path_decisions, _render,
                     _substitute, _tile_offset, find_kernels)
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
        grids={k: v for prog in programs.values() for k, v in prog.grids.items()},
        atomic_lines={k: v for prog in programs.values() for k, v in prog.atomic_lines.items()},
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


def _translate_kernel(kernel, spec: dict, overflow: str = None) -> TritonProgram:
    """翻译一个内核：逐 lane 过程 + 旁条件（+ 原子加的顺序化过程），以及备注。"""
    ctx = kernel_context(kernel, spec, overflow)
    probe = probe_grid(ctx)
    lane, stores = _build_lane(ctx, probe)
    inl_paths = _replay_paths(ctx)
    lane_name = f"{kernel.name}_lane"
    procedures = [(lane_name, lane.text)]
    line_maps = {lane_name: lane.line_map}
    if lane.functional:
        atomic_name, atomic_text, atomic_line = _build_atomic(ctx, lane, inl_paths)
        procedures.append((atomic_name, atomic_text))
        line_maps[atomic_name] = _all_lines(atomic_text, atomic_line)
    side_procedures, side_lines = build_side_conditions(ctx, inl_paths, lane.lifted)
    procedures += side_procedures
    line_maps.update(side_lines)
    for name, text, line in lane.lifting or []:
        procedures.append((name, text))
        line_maps[name] = _all_lines(text, line)
    inl_stores = [a for path in inl_paths for a in path.accesses if a.kind in ("store", "atomic")]
    inl_loads = [a for path in inl_paths for a in path.accesses if a.kind in ("load", "atomic")]
    notes = _build_notes(ctx, lane.body, inl_stores, inl_loads, lane.functional)
    store_line = stores[0].line if stores else 0
    return TritonProgram(kernel.name, procedures, notes, spec, lines=line_maps, trace=lane.body.trace,
                         store_line=store_line, overflow=ctx.overflow,
                         reads={a.ptr for a in lane.body.accesses if a.kind in ("load", "atomic")},
                         writes={a.ptr for a in lane.body.accesses if a.kind in ("store", "atomic")},
                         traces={lane_name: lane.body.trace}, store_lines={lane_name: store_line},
                         overflows={lane_name: ctx.overflow}, grids={lane_name: dict(ctx.grid)},
                         atomic_lines={lane_name: lane.atomic_lines or set()},
                         signature={kernel.name: [[p, "ptr" if p in ctx.pointers else
                                                  "constexpr" if p in ctx.consts else "scalar"]
                                                 for p in ctx.params]})


def _build_lane(ctx, probe):
    """逐 lane 过程：翻译内核体、检查 ensures、拼出过程文本。返回 (LaneProcedure, 写入列表)。"""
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
                      segmented=segmented, barrier_specs=spec["barrier"])
    body.setup(ctx.params)
    if segmented:
        body.view_ptrs = probe_views      # barrier: 不变式在翻译内核体的过程中就要用到
    for stmt in kernel.body:
        body.stmt(stmt)
    stores = [a for a in body.accesses if a.kind in ("store", "atomic")]
    atomic_ptrs = {a.ptr for a in body.accesses if a.kind == "atomic"}
    written = {a.ptr for a in stores}
    if segmented and atomic_ptrs:
        raise TritonError("带 tl.debug_barrier 的内核暂不支持 tl.atomic_add")
    functional = _setup_atomic(ctx, body, atomic_ptrs)
    body.view_ptrs = {p for p in ctx.pointers if ctx.viewable(p, written, body.sum_ptrs)}
    _check_ensures(ctx, body, atomic_ptrs, functional)
    body.spec_mode = True
    ensures = [body.boolean(_parse_expr(text)) for text in spec["ensures"]]
    body.spec_mode = False

    grid_names = list(ctx.grid)
    bound_params = ["n_programs0", "n_programs1"]   # 两个轴的启动程序数总是声明，规约里可以直接引用
    decl = [ctx.scalar_decl(p) for p in ctx.scalars]
    decl += [f"{p}: int" for p in grid_names + bound_params]
    pre = [f"0 <= {v} && {v} < {ctx.grid[v]}" for v in grid_names]
    lifted, lifting = None, []
    if not segmented:
        frames = [f"!({a.mask}) ==> {body.unchanged(a)}" for a in stores if a.mask is not None]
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
        # 每一段各用两张图：mem{k}（这一段的读写）与 mem{k}__old（这一段开始时的内存，
        # frame 条件用）；mem__entry 是内核入口时的内存，old_read 读的是它。
        bases = [("mem", "int")] + ([("memf", "f32")] if ctx.floats else [])
        for base, value in bases:
            for k in range(ctx.segments):
                decl += [f"{base}{k}: [{value}]{value}", f"{base}{k}__old: [{value}]{value}"]
            decl.append(f"{base}__entry: [{value}]{value}")
        float_views = any(ctx.dtypes.get(p) == "f32" for p in body.view_ptrs)
        int_views = any(ctx.dtypes.get(p) != "f32" for p in body.view_ptrs)
        for k in range(ctx.segments):
            if float_views:
                decl.append(f"memf{k}_r: [int]f32")
            if int_views:
                decl.append(f"mem{k}_r: [int]int")
        pre += ctx.requires + ctx.assumes + ctx.disjoint_facts
        lifted = _barrier_lifting(ctx, body)
        for k in range(ctx.segments):
            for base, _ in bases:
                pre.append(f"{base}{k} == {base}{k}__old")
            if float_views:
                pre.append(f"memf{k}_r == memf{k}")
            if int_views:
                pre.append(f"mem{k}_r == mem{k}")
            if k == 0:
                for base, _ in bases:
                    pre.append(f"{base}0__old == {base}__entry")
        # 下一段的前提放在 barrier 之后（assume）：上一段结束时所有 lane 写完的内存满足抬升后的
        # 不变式，没被任何 lane 写过的指针与入口时相同。放在过程的前条件里也说得通，但那样
        # 前面的段出反例时求解器还得给这些量词找模型；放在 barrier 之后，前面的段的反例不受影响
        for k in range(1, ctx.segments):
            facts = [lifted[k - 1]["global"]] + _entry_frames(ctx, written, k)
            pos = body.barrier_positions[k - 1]
            body.stmts[pos:pos] = [(f"assume {text};", body.barrier_lines[k - 1]) for text in facts]
        frames = [f"!({a.mask}) ==> {body.unchanged(a)}"
                  for a in stores if a.seg == ctx.segments - 1 and a.mask is not None]
        lifting = [(_lifting_procedure(ctx, info), info) for info in lifted if info["ptrs"]]
        lifting = [(name, text, body.barrier_lines[info["seg"]]) for (name, text), info in lifting]
    main = [f"procedure {kernel.name}_lane({', '.join(decl)})"]
    main += [f"  requires {c};" for c in pre]
    main += [f"  ensures {c};" for c in ([] if functional else ensures) + frames]
    main.append("{")
    body_text, body_lines = _render(body.stmts)
    main.append(body_text)
    main.append("}")
    # main 此时是 [过程头, 规约…, "{", 函数体, "}"]，函数体第一行的行号是 len(main) - 2；
    # 前面还有 tl.sum 用到的未解释函数声明时再往后挪
    sum_decls = "".join(SUM_DECLS[ty] for ty in sorted(body.used_sums))
    shift = sum_decls.count("\n") + 1 if sum_decls else 0
    line_map = {n + len(main) - 2 + shift: src for n, src in body_lines.items()}
    # 原子加的读-改-写在生成代码里的行号：具体执行时这些访存不能被别的 lane 插进来
    offset = len(main) - 2 + shift
    atomic_lines = set()
    for k in body.atomic_stmts:
        relative = sum(text.count("\n") + 1 for text, _ in body.stmts[:k]) + 1
        atomic_lines.add(relative + offset)
    lane = LaneProcedure(sum_decls + "\n".join(main), line_map, body, functional, ensures,
                         atomic_lines, lifted, lifting)
    return lane, stores


def _same_expr(a: str, b: str) -> bool:
    """两段 Boogie++ 算术文本是不是同一个表达式（按语法树比较，不看括号怎么加）。"""
    from ..boogie_parser import BoogieParser
    from ..parser import ParseError
    try:
        return BoogieParser(a).parse_aexpr() == BoogieParser(b).parse_aexpr()
    except ParseError:
        return a == b


def _entry_frames(ctx, written, k):
    """从没有被任何 lane 写过的指针：第 k 段开始时它与内核入口时相同。

    前提是它与所有被写指针都用 disjoint: 声明了不重叠（否则别的指针的写入可能落在它上面）。
    """
    out = []
    for p in ctx.pointers:
        if p in written or p not in ctx.sizes:
            continue
        if not all(frozenset((p, q)) in ctx.declared for q in written):
            continue
        base, value = ("memf", "f32") if ctx.dtypes.get(p) == "f32" else ("mem", "int")
        out.append(f"forall i: int :: 0 <= i && i < {ctx.sizes[p]} ==> "
                   f"{base}{k}__old[{p} + i] == {base}__entry[{p} + i]")
    return out


def _barrier_lifting(ctx, body):
    """每个 barrier 的不变式抬升：逐 lane 的那一份 -> 对覆盖范围内所有地址成立的形式。

    逐 lane 过程只证"本 lane 写的那几个地址满足不变式"。结合这一段的写写不重叠与覆盖性
    （旁条件），它对覆盖范围内的每个地址都成立：地址 i 由见证 lane 写到、只有它写，
    它的逐 lane 结论就是全局结论。这里为每个 barrier 生成一个过程来证这一步（_lifting_procedure），
    并把得到的全局形式作为下一段的前条件。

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


def _lifting_procedure(ctx, info):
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


def _setup_atomic(ctx, body, atomic_ptrs) -> bool:
    """ensures 里用 atomic_sum(p, i) 时，功能规约放到顺序化的整核过程里证明（见 atomic.py）。"""
    functional = any("atomic_sum(" in text for text in ctx.spec["ensures"])
    if not functional:
        return False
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
                raise TritonError(f"指针 {node.args[0].id} 被 tl.atomic_add 写入，最终内容取决于"
                                  f"调度顺序，不能出现在 ensures 里（用 atomic_sum 给出功能规约）")
            if isinstance(node, ast.Name) and node.id in body.tainted:
                raise TritonError("tl.atomic_add 的返回值取决于调度顺序，不能出现在 ensures 里")


def _replay_paths(ctx) -> list:
    """按分支组合逐条路径在内联模式下重放内核体，拿到只含参数和网格变量的地址表达式。"""
    paths = []
    for decisions in _path_decisions(ctx.kernel.body):
        path = Translator(ctx.pointers, ctx.consts, ctx.sizes, inline=True, two_d=ctx.two_d,
                          decisions=decisions, dtypes=ctx.dtypes, segmented=ctx.segmented)
        path.setup(ctx.params)
        for stmt in ctx.kernel.body:
            path.stmt(stmt)
        path_stores = [a for a in path.accesses if a.kind == "store"]
        if len({(a.seg, a.ptr) for a in path_stores}) != len(path_stores):
            raise TritonError("要求每条路径上每个指针参数最多写一次（有 barrier 时是每一段最多写一次，"
                              "tl.atomic_add 不受限）")
        paths.append(path)
    return paths


def _build_atomic(ctx, lane, inl_paths):
    """原子加的顺序化整核过程，返回 (过程名, 文本, 对应的内核源码行号)。"""
    atomics = [a for a in lane.body.accesses if a.kind == "atomic"]
    body_text, _ = _render(lane.body.stmts)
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
    if ctx.floats:
        notes.append("f32 指针按 IEEE 754 单精度建模：+ - * / 就近舍入，比较遇 NaN 为假；"
                     "tl.maximum / tl.minimum 按 maxNum / minNum（只有一个操作数是 NaN 时返回另一个）。")
    if body.used_sums:
        notes.append("sum(p, a, b) 表示 p[a] + … + p[b-1]，按 lane 从小到大依次相加；"
                     "tl.sum 的输入 tile 在地址里必须步长为 1，只支持 int 指针。")
    if ctx.segmented:
        notes.append("tl.debug_barrier 把内核切成几段：每段各用一张内存图，旁条件只比较同一段内的访存；"
                     "barrier: 行是这一段结束时逐 lane 的结论，验证器把它抬升成对覆盖范围内所有地址"
                     "成立的内存事实交给下一段（要求这一段把涉及的指针整片写满，且不变式里读的是"
                     "本 lane 自己写的地址）。barrier 只能在内核体顶层，所以所有 lane 走到的 barrier"
                     "序列相同；分支或循环里的 barrier、循环里带 barrier 的内核暂不支持。")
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
                    elif label == "barrier":
                        kind = "assert"
                        desc = f"[{name}] barrier: 不变式不成立：这一段结束时本 lane 写的地址不满足它"
                    else:
                        kind = "assert"
                        desc = f"[{name}] 访存越界：{label} 的下标不在 size 声明的范围内"
                    line = src
            r.vc = VC(kind, desc, r.vc.formula, line)
            results.append(r)
    return Report(results, spec_version, source_hash(source),
                  spec_locked=lock is not None,
                  spec_matches_lock=True if lock is not None else None), program
