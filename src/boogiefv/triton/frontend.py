"""翻译与验证的入口：单个内核或多个内核、旁条件生成、规约锁定核对、失败分类。"""

import ast
import re
from ..speclock import SpecLockError, source_hash, triton_spec_hash
from ..vcgen import VC
from ..verify import Report, verify_source
from .atomic import _atomic_procedure, _check_atomic_functional, _is_atomic_balance
from .model import OVERFLOW_RANGES, SUM_DECLS, TritonError, TritonProgram
from .replay import _failed_assert
from .spec import parse_module_spec, parse_spec
from .syntax import (_all_lines, _free_names, _func_name, _is_constexpr, _parse_expr,
                     _path_decisions, _rename, _render, _substitute, _tile_offset, _uses_two_d,
                     find_kernels)
from .translator import Translator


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
