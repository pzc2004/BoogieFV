"""P2P：对称内存上的 put / get 与 signal / wait（多 GPU 第二阶段）。

文件开头的 docstring 里写 symmetric: <指针> …，内核里用 triton_dist.rank() / num_ranks() /
symm_at()。用到了这些的内核按 rank 各翻译一份（ranks: 是确切的 rank 数）：每个实例的逐 lane
过程里，本 rank 的内存是 mem，别的 rank 的内存是 __peer{j}。跨 rank 的先后只来自标志上的
release/acquire：

  置位  tl.atomic_xchg(triton_dist.symm_at(flag_ptr, j) + idx, 值, sem="release", scope="sys")
  等待  while tl.atomic_add(flag_ptr + idx, 0, sem="acquire", scope="sys") == 值: pass

这一层做三件事：

  1. 死锁：等待 → 能满足它的置位（别的 rank 写到本 rank 的）→ 那个 rank 在置位之前的等待……
     这条依赖链不能成环（不动点：没有前置等待的置位先算"安全"，有安全候选的等待算"安全"）。
  2. release: 行说的是置位之前本 rank 写的数据满足什么；等待之后这些事实对等待方成立：信号方
     写到等待方的数据在等待方的 mem 里，信号方自己的本地内存在等待方那里是 __peer{信号方}。
  3. 没有隔着标志的跨 rank 读写（一方的 put / get、另一方的本地读写）要证地址不同。

没有 release: 行时等待可能在入口时就退出（与单内核的标志一样），所以不检查死锁，等待之后的
跨 rank 读写也不享受"隔着标志"的豁免。
"""

import ast
import re

from .flags import (_access_guard, _flag_form, _releases_value, flag_witness, lift_release,
                    release_lifting_procedure)
from .model import TritonError
from .syntax import _affine_offset, _all_lines, _func_name, _rename, _substitute

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def uses_p2p(kernel) -> bool:
    """内核里有没有用到 triton_dist.*（rank / num_ranks / symm_at）。"""
    return any(isinstance(n, ast.Call) and _func_name(n.func).startswith("triton_dist.")
               for n in ast.walk(kernel))


def _subst_names(text: str, mapping: dict) -> str:
    return _IDENT.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def _lane_store(prep, a):
    """逐 lane 过程里与内联重放里那次置位对应的访存（按源码行号与指针对应）。"""
    same = [s for s in prep.lane.body.accesses
            if s.kind in ("store", "atomic") and s.line == a.line and s.ptr == a.ptr]
    if len(same) != 1:
        raise TritonError(f"第 {a.line} 行对标志指针 {a.ptr} 的置位在逐 lane 过程里对应 {len(same)} 处，"
                          f"无法确定指的是哪一处（同一行只写一次）")
    return same[0]


def _lane_wait(prep, w):
    return next(x for x in prep.lane.body.waits if x.line == w.line)


def _same_access(x, a) -> bool:
    """两条路径上的同一条置位语句。"""
    return (x.line, x.ptr, x.kind, x.index, getattr(x, "value", None)) == \
           (a.line, a.ptr, a.kind, a.index, getattr(a, "value", None))


def _same_wait(v, w) -> bool:
    return (v.line, v.ptr, v.index, v.op, v.value, tuple(v.path)) == \
           (w.line, w.ptr, w.index, w.op, w.value, tuple(w.path))


def _ranges(ctx, suffix=""):
    return " && ".join(f"0 <= {v}{suffix} && {v}{suffix} < {ctx.grid[v]}" for v in ctx.grid)


def finish(preps, ranks: int, spec: dict) -> list:
    """跨 rank 的部分。preps 是每个 rank 的 _prepare_kernel 结果；返回每个实例的附加内容：
    {"procedures": [(名字, 文本, 行号)], "labels": {...}, "line_maps": {...}, "notes": [...]}。"""
    texts = spec["release"]
    out = [{"procedures": [], "labels": {}, "line_maps": {}, "notes": []} for _ in preps]
    flags = set()
    for prep in preps:
        for path in prep.inl_paths:
            flags |= path.flag_ptrs

    # ---- 1. 语义检查；release: 行在置位处的逐 lane 断言与抬升 ----
    infos, inserts, lifting = {}, {}, {}
    for prep in preps:
        ctx, body = prep.ctx, prep.lane.body
        ordered = sorted(prep.releases, key=lambda item: item[0].line)
        if texts and not ordered:
            raise TritonError("release: 行说的是标志指针的置位，但内核里没有等待读这个指针，它就不算标志指针（先写 while tl.load(标志) == 0: pass 这样的等待，再对标志置位）")
        if texts and len(texts) != len(ordered):
            raise TritonError(f"内核里有 {len(ordered)} 处对标志指针的置位，需要写 {len(ordered)} 行 release:"
                              f"（每处置位一行，现在 {len(texts)} 行）")
        waited = {w.ptr for w in prep.waits}
        ins, lift, info = [], [], {}
        for j, ((a, form, ordering), text) in enumerate(zip(ordered, texts)):
            if a.peer is None:
                if a.ptr in waited:
                    raise TritonError(f"第 {a.line} 行置的是本 rank 自己在等的标志 {a.ptr}："
                                      f"P2P 内核里置位要写到别的 rank（triton_dist.symm_at）")
                continue
            if not ordering or a.scope != "sys":
                raise TritonError(f"第 {a.line} 行对别的 rank 的置位要带 release 语义且 scope=\"sys\"")
            same = _lane_store(prep, a)
            info[j] = lift_release(ctx, body, same, text, j)
            ins.append((body.store_positions[id(same)], [(f"assert {info[j]['assert']};", a.line)]))
            lift.append((f"{ctx.kernel.name}_release{j}", release_lifting_procedure(ctx, info[j]), a.line))
        for w in prep.waits:
            if not w.ordering or w.scope != "sys":
                raise TritonError(f"第 {w.line} 行的等待要带 acquire 语义且 scope=\"sys\"（等的是别的 rank 的置位）")
        infos[ctx.rank], inserts[ctx.rank], lifting[ctx.rank] = info, ins, lift

    # ---- 2. 每个等待的候选置位（别的 rank 写到本 rank 的）----
    candidates = {}
    for prep in preps:
        w_rank = prep.ctx.rank
        for k, w in enumerate(prep.waits):
            cands = []
            for src in preps:
                if src.ctx.rank == w_rank:
                    continue
                for j, (a, form, _ordering) in enumerate(src.releases):
                    if a.peer == w_rank and a.ptr == w.ptr and _releases_value(w, a):
                        cands.append((src.ctx.rank, j))
            candidates[(w_rank, k)] = cands
    earlier = {}      # 置位之前本 rank 的等待
    for prep in preps:
        body, r = prep.lane.body, prep.ctx.rank
        for j, (a, form, _ordering) in enumerate(prep.releases):
            pos = body.store_positions[id(_lane_store(prep, a))]
            # 等待的记录位置是它结束的地方，置位的记录位置是它开始的地方
            earlier[(r, j)] = [(r, k) for k, w in enumerate(prep.waits)
                               if body.wait_positions[id(_lane_wait(prep, w))] <= pos]

    # ---- 3. 死锁：等待 → 置位 → 置位之前的等待 不成环 ----
    safe_w, safe_r = set(), set()
    if texts:        # 没有 release: 行时等待可以在入口时就退出，不依赖任何置位
        changed = True
        while changed:
            changed = False
            for prep in preps:
                r = prep.ctx.rank
                for j in range(len(prep.releases)):
                    if (r, j) not in safe_r and all(p in safe_w for p in earlier[(r, j)]):
                        safe_r.add((r, j))
                        changed = True
                for k in range(len(prep.waits)):
                    if (r, k) not in safe_w and any(c in safe_r for c in candidates[(r, k)]):
                        safe_w.add((r, k))
                        changed = True
        for prep in preps:
            for k, w in enumerate(prep.waits):
                if (prep.ctx.rank, k) in safe_w:
                    continue
                chain, seen, cur = [], set(), (prep.ctx.rank, k)
                while cur not in seen:
                    seen.add(cur)
                    chain.append(cur)
                    nxt = [c for c in candidates[cur] if c not in safe_r]
                    prev = [p for p in earlier[nxt[0]] if p not in safe_w] if nxt else []
                    if not prev:
                        break
                    cur = prev[0]
                steps = []
                for (r, kk) in chain:
                    src = preps[r]
                    steps.append(f"rank {r} 第 {src.waits[kk].line} 行的等待")
                raise TritonError("跨 rank 等待成环：" + " → ".join(steps) + " → …（每个等待都等一个"
                                  "自己也在等的 rank 的置位）")

    # ---- 4. 等待之后假设 release: 的事实；把断言与假设插进各实例的函数体 ----
    for prep in preps:
        w_rank, body = prep.ctx.rank, prep.lane.body
        ins = inserts[w_rank]
        if texts:
            for k, w in enumerate(prep.waits):
                own = _lane_wait(prep, w)
                stmts, facts = [], []
                for (r, j) in candidates[(w_rank, k)]:
                    if (r, j) not in safe_r:
                        continue
                    src = preps[r]
                    a, form, _ordering = src.releases[j]
                    r0, r1, decls, setup, exact = flag_witness(f"{k}_{j}", _flag_form(prep.ctx, w.offset), form)
                    block = str(src.ctx.grid["__lane0"])
                    guard = _substitute(_access_guard(src.ctx, a), {"__pid0": r0, "__lane0": r1})
                    in_range = f"0 <= {r0} && {r0} < n_programs0 && 0 <= {r1} && {r1} < {block}"
                    release_guard = _substitute(_access_guard(src.ctx, a), {"__pid0": r0})
                    premises = [f"(({_substitute(release_guard, item['lanes'])}) ==> "
                                f"(({_substitute(item['guard'], {'__pid0': r0})}) ==> "
                                f"({_substitute(item['goal'], {'__pid0': r0})})))"
                                for item in infos[r][j]["lanes"]]
                    # 信号方写到等待方的数据（它的 __peer{等待方}）在等待方的 mem 里；
                    # 信号方自己的本地内存在等待方那里是 __peer{信号方}
                    ren = {"mem": f"__peer{r}", "memf": f"__peerf{r}",
                           "mem__old": f"__peer{r}__old", "memf__old": f"__peerf{r}__old",
                           f"__peer{w_rank}": "mem", f"__peerf{w_rank}": "memf",
                           f"__peer{w_rank}__old": "mem__old", f"__peerf{w_rank}__old": "memf__old"}
                    facts.append(_subst_names(
                        f"({exact} && {in_range} && ({guard}) && {' && '.join(premises)})", ren))
                    stmts += [(text, own.line) for text in decls + setup]
                stmts.append((f"assume {' || '.join(facts) or 'false'};", own.line))
                ins.append((body.wait_positions[id(own)], stmts))
        for pos, stmts in sorted(ins, key=lambda item: -item[0]):
            body.stmts[pos:pos] = stmts

    # ---- 5. 死锁检查过程、入口检查、release 抬升过程 ----
    for prep in preps:
        ctx, extra = prep.ctx, out[prep.ctx.rank]
        for name, text, line in lifting[ctx.rank]:
            extra["procedures"].append((name, text, line))
            extra["labels"][name] = "release 不变式的抬升：见证 lane 在置位处的逐 lane 结论推出它写到目标 rank 的地址上成立"
        scalars = ", ".join([ctx.scalar_decl(p) for p in ctx.scalars + ["n_programs0", "n_programs1"]])
        decl = f"{scalars}, mem: [int]int, mem__old: [int]int"
        if ctx.floats:
            decl += ", memf: [int]f32, memf__old: [int]f32"
        hyps = ([f"({_ranges(ctx)}) ==> ({r})" for r in ctx.requires] + ctx.fresh
                + ctx.assumes + ctx.disjoint_facts)
        for k, w in enumerate(prep.waits):
            exit_on_entry = f"mem__old[{w.index}]" + (f" != {w.value}" if w.op == "==" else f" == {w.value}")
            decls, setup, cands = [], [], []
            for (r, j) in candidates[(ctx.rank, k)]:
                if texts and (r, j) not in safe_r:
                    continue    # 依赖别的等待的置位：没有 release: 行时等待可以在入口时退出，不查
                src = preps[r]
                a, form, _ordering = src.releases[j]
                r0, r1, w_decls, w_setup, exact = flag_witness(f"r{k}_{j}", _flag_form(prep.ctx, w.offset), form)
                decls += [f"  {text}" for text in w_decls]
                setup += [f"  {text}" for text in w_setup]
                guard = _substitute(_access_guard(src.ctx, a), {"__pid0": r0, "__lane0": r1})
                block = str(src.ctx.grid["__lane0"])
                in_range = f"0 <= {r0} && {r0} < n_programs0 && 0 <= {r1} && {r1} < {block}"
                cands.append(f"({exact} && {in_range} && ({guard}))")
            name = f"{ctx.kernel.name}_wait_{k + 1}"
            lines = [f"procedure {name}({decl}, __pid0: int, __lane0: int)",
                     f"  requires {_ranges(ctx)};"]
            lines += [f"  requires {c};" for c in hyps]
            lines += [f"  requires ({cond});" for cond in w.path]
            lines += ["{"] + decls + setup
            lines.append(f"  assert {' || '.join([exit_on_entry] + cands)};")
            lines.append("}")
            text = "\n".join(lines)
            extra["procedures"].append((name, text, w.line))
            extra["labels"][name] = (f"死锁检查：第 {w.line} 行等待 {w.ptr} 的 lane 有一个不依赖它自己的 rank "
                                     f"先把同一个地址置成能退出等待的值（没有就永远等不到）")
            if texts:
                name = f"{ctx.kernel.name}_flaginit_{k + 1}"
                held = f"mem__old[{w.index}]" + (f" == {w.value}" if w.op == "==" else f" != {w.value}")
                lines = [f"procedure {name}({decl}, __pid0: int, __lane0: int)",
                         f"  requires {_ranges(ctx)};"]
                lines += [f"  requires {c};" for c in hyps]
                lines += [f"  requires ({cond});" for cond in w.path]
                lines += [f"  ensures {held};", "{ }"]
                text = "\n".join(lines)
                extra["procedures"].append((name, text, w.line))
                extra["labels"][name] = (f"入口检查：第 {w.line} 行等待的标志在入口时还没被置位"
                                         f"（否则等待可能立即退出，release: 的数据不来自别的 rank 的置位）")

    # ---- 6. 跨 rank 的读写独立：没有隔着标志的 put / get 与本地读写要证地址不同 ----
    # 只在有 release: 行时豁免：那时入口检查保证等待只能由内核里的置位满足。
    # 跨 rank 的先后有传递性：rank s 在置位 j 之前的访存先于 rank w 在等待 k 之后的访存，
    # 记作 (s, j) ∈ B[w, k]。直接配对的置位与等待算一步；同一个 rank 里程序顺序在前的置位、
    # 以及在置位之前那些等待的 B 也算进来（环形 all-reduce 的第 0 轮写入先于后面各轮的 put，
    # 靠的就是这条链）。
    exempt = set()
    if texts:
        pos_set = {(prep.ctx.rank, j): prep.lane.body.store_positions[id(_lane_store(prep, a))]
                   for prep in preps for j, (a, _form, _ordering) in enumerate(prep.releases)}
        pos_wait = {(prep.ctx.rank, k): prep.lane.body.wait_positions[id(_lane_wait(prep, w))]
                    for prep in preps for k, w in enumerate(prep.waits)}
        B = {(prep.ctx.rank, k): set() for prep in preps for k in range(len(prep.waits))}
        changed = True
        while changed:
            changed = False
            for (w, k), reached in B.items():
                # 已到达的也要再过一遍：别的 rank 的等待之后可能刚算出新的项
                todo = list(reached) + [c for c in candidates[(w, k)] if c in safe_r and c not in reached]
                done = set()
                while todo:
                    (s, j) = todo.pop()
                    if (s, j) in done:
                        continue
                    done.add((s, j))
                    if (s, j) not in reached:
                        reached.add((s, j))
                        changed = True
                    for jj in range(len(preps[s].releases)):      # rank s 里更早的置位
                        if pos_set[(s, jj)] < pos_set[(s, j)] and (s, jj) not in reached:
                            todo.append((s, jj))
                    for kk in range(len(preps[s].waits)):         # rank s 里置位之前的等待
                        if pos_wait[(s, kk)] <= pos_set[(s, j)]:
                            todo += [c for c in B[(s, kk)] if c not in reached]
        for prep in preps:
            w = prep.ctx.rank
            for k, w_obj in enumerate(prep.waits):
                for (s, j) in B[(w, k)]:
                    a = preps[s].releases[j][0]
                    for path_s in preps[s].inl_paths:
                        # 同一条置位语句在各条路径上各有一个访存记录
                        for pos, x in enumerate(path_s.accesses):
                            if _same_access(x, a):
                                break
                        else:
                            continue
                        for x in path_s.accesses[:pos]:      # 置位之前信号方的访存
                            for path_w in prep.inl_paths:
                                for v in path_w.waits:
                                    if not _same_wait(v, w_obj):
                                        continue
                                    for y in path_w.accesses[v.position:]:   # 等待之后等待方的访存
                                        if x.peer is None and y.peer is None:
                                            continue   # 各自写自己的内存
                                        exempt.add((id(x), id(y)))
                                        exempt.add((id(y), id(x)))
    for prep in preps:
        r, ctx, extra = prep.ctx.rank, prep.ctx, out[prep.ctx.rank]
        scalars = ", ".join([ctx.scalar_decl(p) for p in ctx.scalars + ["n_programs0", "n_programs1"]])
        hyps = ctx.assumes + ctx.disjoint_facts
        for j in range(ranks):
            if j == r:
                continue
            other = preps[j]
            xs = [x for path in prep.inl_paths for x in path.accesses if x.peer == j]
            ys = [y for path in other.inl_paths for y in path.accesses if y.peer is None]
            grid_r = list(ctx.grid)
            n = 0
            for x in xs:
                for y in ys:
                    if x.ptr in flags or y.ptr in flags or x.kind == y.kind == "atomic" or x.kind == y.kind == "load":
                        continue
                    if (id(x), id(y)) in exempt or (id(y), id(x)) in exempt:
                        continue
                    n += 1
                    name = f"{ctx.kernel.name}_peer{j}_indep_{n}"
                    lines = [f"procedure {name}({scalars}, __pid0: int, __lane0: int, __pid0_1: int, __lane0_1: int)",
                             f"  requires {_ranges(other.ctx)};", f"  requires {_ranges(ctx, '_1')};"]
                    lines += [f"  requires {c};" for c in hyps + other.ctx.assumes + other.ctx.disjoint_facts]
                    lines += [f"  requires ({cond});" for cond in y.path]
                    lines += [f"  requires ({_rename(cond, '_1', grid_r)});" for cond in x.path]
                    lines.append(f"  ensures (({_access_guard(other.ctx, y)}) && ({_rename(_access_guard(ctx, x), '_1', grid_r)}))"
                                 f" ==> ({y.index} != {_rename(x.index, '_1', grid_r)});")
                    lines.append("{ }")
                    text = "\n".join(lines)
                    extra["procedures"].append((name, text, x.line))
                    extra["labels"][name] = (f"数据竞争检查（跨 rank）：rank {r} 第 {x.line} 行对 rank {j} 的"
                                             f"{'写' if x.kind != 'load' else '读'}与 rank {j} 第 {y.line} 行的"
                                             f"{'写' if y.kind != 'load' else '读'}之间没有隔着标志，地址必须不同")
        extra["notes"].append(
            f"本内核按 rank 各翻译一份（{ranks} 个 rank）：本 rank 的内存是 mem，别的 rank 的内存是 __peer{{j}}。"
            f"跨 rank 的先后只来自标志上的 release/acquire；死锁检查证明每个等待都由一个不依赖它自己的 rank 先置位。"
            + ("release: 行说的是置位之前本 rank 写的数据满足什么，等待之后对等待方成立"
               "（信号方写到等待方的数据在等待方的 mem 里，信号方自己的内存在等待方那里是 "
               "__peer{信号方}）；入口时等待的标志必须还没被置位（用 requires: 说明）。"
               if texts else "没有 release: 行：等待可能在入口时就退出，不检查死锁，"
               "等待之后读别的 rank 写的数据按无序处理。")
            + "没有隔着标志（直接配对，或经由别的 rank 的置位与等待传递）的跨 rank 读写要证地址不同；"
              "写到别的 rank 的地址不参与覆盖性检查。")
    return out
