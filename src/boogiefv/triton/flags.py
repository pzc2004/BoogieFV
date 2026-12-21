"""自旋等待与标志指针：检查它们的写法。

等待写成 while tl.load(p + off) == c: pass（也可以是 !=），置位写成 tl.store(p + off, v)，
v 是整数常量。被某个等待读过的指针是标志指针，只能用于这两种访问。死锁检查的过程在
side_conditions._deadlock：每个等待标志的 lane 都有一个排名更小的 lane 先把它等的地址置成
能退出等待的值。
"""

import ast
import itertools
import re

from .concurrency import _lane_axes, _pid_axes, _same_expr
from .model import TritonError
from .syntax import _affine_offset, _func_name, _parse_expr, _substitute


def _int_literal(text: str):
    """Boogie++ 文本是不是整数字面量（1、(-1)）；是就返回它的值。"""
    t = text.strip()
    while t.startswith("(") and t.endswith(")"):
        t = t[1:-1].strip()
    return int(t) if re.fullmatch(r"-?\d+", t) else None


def _flag_form(ctx, text: str):
    """标志地址的形式 (程序号系数, lane 系数, 常数项)。P2P 里地址可以是编译期常量
    （别的 rank 算出来的下标），这时取它的值。"""
    form = _affine_offset(text)
    if form is None and ctx.peers is not None:
        from .replay import _eval_int
        value = _eval_int(text, {})
        if value is not None:
            form = (0, 0, value)
    return form


def _releases_value(w, a) -> bool:
    """置位写的值能不能让等待 w 退出。"""
    v = _int_literal(a.value)
    return (w.op == "==" and v != w.value) or (w.op == "!=" and v == w.value)


def flag_witness(tag, w_form, r_form):
    """解"置位地址 == 等待地址"：返回 (见证程序号变量, 见证 lane 变量, 声明, 赋值, 方程成立的公式)。

    等待地址是 aw * __pid0 + bw * __lane0 + cw，置位地址是 ar * 程序号 + br * lane 下标 + cr。
    置位地址与 lane 无关时（br = 0）见证 lane 取等待者自己的 lane，程序号由方程解出；与 lane
    有关且 lane 系数为 1 时按"商和余数"拆成程序号与 lane 下标。
    """
    aw, bw, cw = w_form
    ar, br, cr = r_form
    r0, r1 = f"__w{tag}p", f"__w{tag}l"
    need = f"(({aw} * __pid0) + ({bw} * __lane0) + {cw - cr})"
    decls = [f"var {r0}: int;", f"var {r1}: int;"]
    if br == 0 and ar > 0:
        setup = [f"{r1} := __lane0;", f"{r0} := {need} div {ar};"]
        exact = f"({ar} * {r0}) == {need}"
    elif br == 0 and ar < 0:
        setup = [f"{r1} := __lane0;", f"{r0} := (0 - {need}) div {-ar};"]
        exact = f"({ar} * {r0}) == {need}"
    elif br == 1 and ar > 0:
        setup = [f"{r0} := {need} div {ar};", f"{r1} := {need} mod {ar};"]
        exact = f"(({ar} * {r0}) + {r1}) == {need}"
    elif br == 1 and ar == 0:
        setup = [f"{r0} := __pid0;", f"{r1} := {need};"]
        exact = "true"
    else:   # 所有 lane 置同一个地址
        setup = [f"{r0} := __pid0;", f"{r1} := __lane0;"]
        exact = f"{need} == 0"
    return r0, r1, decls, setup, exact


def _access_guard(ctx, a) -> str:
    """一次写入实际发生的条件：路径条件、掩码、落在声明的缓冲区范围内（与旁条件里的 guard 相同）。"""
    parts = list(a.path) + ([a.mask] if a.mask else [])
    size = ctx.sizes.get(a.ptr)
    if size is not None:
        parts.append(f"0 <= {a.index} - {a.ptr} && {a.index} - {a.ptr} < {size}")
    return " && ".join(f"({part})" for part in parts) if parts else "true"


def _lane_guard(ctx, body, state, s) -> str:
    """逐 lane 过程里一次写入的条件，按不变式的规则展开（局部变量换成定义式，布尔 tile 换成公式）。

    抬升后的前提要拿到等待方的过程里去用，只能出现参数、常量、网格变量和内存图的名字。
    """
    parts = [body.invariant(cond, state) for cond in s.path]
    if s.mask_node is not None:
        parts.append(body.invariant(s.mask_node, state))
    size = ctx.sizes.get(s.ptr)
    if size is not None:
        index = body.inv_arith(_parse_expr(s.index), state)
        parts.append(f"0 <= {index} - {s.ptr} && {index} - {s.ptr} < {size}")
    text = " && ".join(f"({part})" for part in parts) if parts else "true"
    # ite / div / mod 是 Boogie++ 的运算符（rank 算出来的下标展开后就是它们），不算局部变量
    allowed = (set(ctx.params) | set(ctx.consts) | set(ctx.grid)
               | {"n_programs0", "n_programs1", "true", "false", "ite", "div", "mod"})
    left = {n for n in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
            if n not in allowed and not re.fullmatch(r"memf?\d*(__old)?", n)}
    if left:
        raise TritonError(f"release: 置位之前第 {s.line} 行的写入，它的地址或掩码依赖局部变量 "
                          f"{'、'.join(sorted(left))}，无法抬升到等待方")
    return text


def lift_release(ctx, body, a, text, j):
    """一条 release: 不变式的抬升信息：置位之前本 lane 写的每个地址上，不变式都成立。

    做法与 barrier 不变式的抬升相同（concurrency.lift_barrier_invariants），区别是不用块内
    覆盖性：只说本 lane 写过的地址，不说整个 tile。
    """
    state = body.store_states[id(a)]
    stores = body.store_paths[id(a)]
    written = {s.ptr for s in stores}
    expanded = {name: entry[0] for name, entry in body.pure_defs(state).items()}

    def offset_text(s):
        return _substitute(s.offset, expanded)

    # 整行只解析一次：invariant() 收到的是同一棵语法树，offsets / peers 才能按 read 调用的节点对上
    node = _parse_expr(text)
    lifted = {}
    entry = set()
    for call in ast.walk(node):
        if not (isinstance(call, ast.Call) and _func_name(call.func) == "read"):
            continue
        ptr, offset = call.args[0], call.args[1]
        if not (isinstance(ptr, ast.Name) and ptr.id in written):
            # 读的是本 lane 没写过的指针：值与入口时相同。单内核里不抬升；P2P 里信号方的入口内存
            # 对等待方是 __peer{信号方}__old，事实要带过去
            if ctx.peers is not None:
                entry.add(id(call))
            continue
        e_text = body.inv_arith(offset, state)
        own = [s for s in stores if s.ptr == ptr.id and _same_expr(offset_text(s), e_text)]
        if not own:
            raise TritonError(f"release: 里的 read({ptr.id}, …) 不是置位之前本 lane 写的地址；"
                              f"本 lane 在置位之前写 {ptr.id} 的偏移是 "
                              f"{'、'.join(sorted({s.offset for s in stores if s.ptr == ptr.id})) or '（没有）'}")
        lifted[ptr.id] = (call, own)
    if not lifted:
        raise TritonError("release: 要说明置位之前本 lane 写的内容（read 的指针在本 lane 置位之前被写过）")
    # P2P：写到别的 rank 的地址，从那个 rank 的内存里读（同一地址写了几次时算最近那次）
    peers = {id(call): own[-1].peer for call, own in lifted.values()
             if getattr(own[-1], "peer", None) is not None}
    lanes, sizes = _lane_axes(ctx)
    lane_text = body.invariant(node, state, views=False, peers=peers, entry=entry)
    items = []
    for combo in itertools.product(*(range(n) for n in sizes)):
        subst = {lane: str(c) for lane, c in zip(lanes, combo)}
        lane_concl = _substitute(lane_text, subst)
        for ptr, (call, own) in sorted(lifted.items()):
            for s in own:
                coord = _substitute(offset_text(s), subst)
                goal = _substitute(body.invariant(node, state, views=False, offsets={id(call): coord},
                                                  peers=peers, entry=entry), subst)
                items.append({"lane": lane_concl, "goal": goal, "lanes": subst,
                              "guard": _substitute(_lane_guard(ctx, body, state, s), subst)})
    return {"release": j, "line": a.line, "lanes": items, "peers": sorted(set(peers.values())),
            "assert": body.invariant(node, state, views=False, peers=peers, entry=entry)}


def release_lifting_procedure(ctx, info):
    """抬升过程：见证 lane（程序号取置位程序的，lane 下标取常数）的逐 lane 结论推出不变式在它写的地址上成立。"""
    pids = _pid_axes(ctx)
    decl = [ctx.scalar_decl(p) for p in ctx.scalars] + [f"{name}: int" for name in pids]
    decl += ["n_programs0: int", "n_programs1: int", "mem: [int]int", "mem__old: [int]int"]
    if ctx.floats:
        decl += ["memf: [int]f32", "memf__old: [int]f32"]
    peer_facts = []
    if ctx.peers is not None:            # P2P：别的 rank 的内存与它入口时的内存
        for j in range(ctx.peers):
            if j == ctx.rank:
                continue
            decl += [f"__peer{j}: [int]int", f"__peer{j}__old: [int]int"]
            peer_facts.append(f"__peer{j} == __peer{j}__old")
            if ctx.floats:
                decl += [f"__peerf{j}: [int]f32", f"__peerf{j}__old: [int]f32"]
                peer_facts.append(f"__peerf{j} == __peerf{j}__old")
    else:
        for j in info.get("peers", ()):  # 写到别的 rank 的数据在那个 rank 的内存图里（没有 P2P 上下文时）
            decl += [f"__peer{j}: [int]int"]
            if ctx.floats:
                decl += [f"__peerf{j}: [int]f32"]
    ranges = " && ".join(f"0 <= {name} && {name} < {ctx.grid[name]}" for name in pids)
    lines = [f"procedure {ctx.kernel.name}_release{info['release']}({', '.join(decl)})",
             f"  requires {ranges};"]
    lines += [f"  requires {c};" for c in peer_facts]
    lines += [f"  requires {c};" for c in ctx.assumes + ctx.disjoint_facts]
    lines.append("{")
    for item in info["lanes"]:
        lines.append(f"  assume {item['lane']};")   # 逐 lane 过程在置位处对每个 lane 验证过的结论
        lines.append(f"  assert {item['goal']};")
    lines.append("}")
    return "\n".join(lines)


def setup_release(ctx, body, waits, releases):
    """release: 行（每处置位一行，按源码顺序）：逐 lane 过程在置位处断言它；等待之后，假设
    "置位它的那个 lane 在置位之前写的每个地址上它都成立"。

    等待之后能假设哪些事实，取决于死锁检查里的见证 lane：每个候选置位取同一个见证，事实只在
    见证成立（地址方程有解、见证在范围内、确实执行那次置位、排名更小）时成立。入口时标志已经
    能退出等待的话没有任何事实，所以 side_conditions._flag_init 要求入口时标志还没被置位。
    返回抬升过程 [(名字, 文本, 行号)]。
    """
    texts = ctx.spec["release"]
    if not texts:
        return []
    ordered = sorted(releases, key=lambda item: item[0].line)
    if texts and not ordered:
        raise TritonError("release: 行说的是标志指针的置位，但内核里没有等待读这个指针，它就不算标志指针（先写 while tl.load(标志) == 0: pass 这样的等待，再对标志置位）")
    if len(texts) != len(ordered):
        raise TritonError(f"内核里有 {len(ordered)} 处对标志指针的置位，需要写 {len(ordered)} 行 release:"
                          f"（每处置位一行，现在 {len(texts)} 行）")
    block = str(ctx.grid["__lane0"])
    # 逐 lane 过程里的那一次置位（内联重放与逐 lane 翻译的访存记录是两个对象，按源码行号对应）
    lanes_stores = [s for s in body.accesses if s.kind in ("store", "atomic")]
    inserts, lifting, infos = [], [], {}
    for j, ((a, form, ordering), text) in enumerate(zip(ordered, texts)):
        if not ordering:
            raise TritonError(f"第 {a.line} 行对标志指针 {a.ptr} 的置位要写成 "
                              f"tl.atomic_xchg(标志, 值, sem=\"release\")："
                              f"普通的 tl.store 没有顺序保证，release: 的数据传递依赖它")
        same = [s for s in lanes_stores if s.kind in ("store", "atomic") and s.line == a.line
                and s.ptr == a.ptr]
        if len(same) != 1:
            raise TritonError(f"第 {a.line} 行对标志指针 {a.ptr} 的置位在逐 lane 过程里对应 {len(same)} 处，"
                              f"无法确定 release: 指的是哪一处（同一行只写一次）")
        info = lift_release(ctx, body, same[0], text, j)
        infos[j] = info
        state = body.store_states[id(same[0])]
        inserts.append((body.store_positions[id(same[0])],
                        [(f"assert {body.invariant(text, state)};", a.line)]))
        lifting.append((f"{ctx.kernel.name}_release{j}", release_lifting_procedure(ctx, info), a.line))
    for k, w in enumerate(waits, 1):
        if not w.ordering:
            raise TritonError(f"第 {w.line} 行的等待要写成 tl.atomic_add(标志, 0, sem=\"acquire\") 或 "
                              f"tl.atomic_cas(标志, c, c, sem=\"acquire\")：普通的 tl.load 没有顺序保证，"
                              f"release: 的数据传递依赖它")
        own = next(x for x in body.waits if x.line == w.line)
        stmts, facts = [], []
        for j, (a, form, _ordering) in enumerate(ordered, 1):
            if a.ptr != w.ptr or not _releases_value(w, a):
                continue
            r0, r1, decls, setup, exact = flag_witness(f"{k}_{j}", _affine_offset(w.offset), form)
            guard = _substitute(_access_guard(ctx, a), {"__pid0": r0, "__lane0": r1})
            in_range = f"0 <= {r0} && {r0} < n_programs0 && 0 <= {r1} && {r1} < {block}"
            rank = f"(({r0} * {block}) + {r1}) < ((__pid0 * {block}) + __lane0)"
            # 每个 lane 的事实以"该 lane 自己执行了置位"为前提：只有执行了置位的 lane，它之前写的东西
            # 才保证对等待方可见
            release_guard = _substitute(_access_guard(ctx, a), {"__pid0": r0})
            premises = [f"(({_substitute(release_guard, item['lanes'])}) ==> "
                        f"(({_substitute(item['guard'], {'__pid0': r0})}) ==> "
                        f"({_substitute(item['goal'], {'__pid0': r0})})))" for item in infos[j - 1]["lanes"]]
            facts.append(f"({exact} && {in_range} && ({guard}) && {rank} && {' && '.join(premises)})")
            stmts += [(text, own.line) for text in decls + setup]
        stmts.append((f"assume {' || '.join(facts) or 'false'};", own.line))
        inserts.append((body.wait_positions[id(own)], stmts))
    for pos, stmts in sorted(inserts, key=lambda item: -item[0]):
        body.stmts[pos:pos] = stmts
    return lifting


def check_flags(ctx, inl_paths, flag_ptrs=()):
    """检查标志指针的用法，返回 (等待列表, 置位列表)。

    置位列表的每一项是 (Access, (程序号系数, lane 系数, 常数项), 是否带 release 语义)。内核里
    没有自旋等待时返回 ([], [])。各条重放路径上同一条语句只算一次。flag_ptrs 是模块级 alias:
    声明成标志的指针：它们在别的内核里被等待，本内核里只有置位。
    """
    flags = set(flag_ptrs)
    for path in inl_paths:
        flags |= path.flag_ptrs
    if not flags:
        return [], []
    if ctx.segmented:
        raise TritonError("自旋等待暂不支持与 tl.debug_barrier 同用")
    if set(ctx.grid) != {"__pid0", "__lane0"}:
        raise TritonError("自旋等待暂只支持一维 grid（一个程序号轴、一个 lane 轴）")
    if not str(ctx.grid["__lane0"]).isdigit():
        raise TritonError("自旋等待需要 lane 轴的块长是整数常量")

    waits, seen = [], set()
    for path in inl_paths:
        for w in path.waits:
            key = (w.line, w.ptr, w.index, w.op, w.value, tuple(w.path))
            if key in seen:
                continue
            seen.add(key)
            if _flag_form(ctx, w.offset) is None:
                raise TritonError(f"第 {w.line} 行等待的标志地址 {w.offset} 只支持程序号与 lane 下标的"
                                  f"整数线性组合（<程序号> * <常数> + <lane 下标> + <常数>）")
            waits.append(w)

    releases, seen = [], set()
    for path in inl_paths:
        for a in path.accesses:
            if a.ptr not in flags:
                continue
            key = (a.line, a.index, a.value, tuple(a.path))
            if key in seen:
                continue
            seen.add(key)
            if a.kind == "atomic" and a.op != "xchg":
                raise TritonError(f"第 {a.line} 行对标志指针 {a.ptr} 的原子操作只能是交换 "
                                  f"tl.atomic_xchg(标志, 常量, sem=\"release\")（原子加的结果不是固定值）")
            if a.kind not in ("store", "atomic"):
                raise TritonError(f"标志指针 {a.ptr} 只能用于自旋等待（while tl.load(...) == 常量: pass）"
                                  f"和置位（tl.store / tl.atomic_xchg，整数常量），第 {a.line} 行不是")
            if a.mask is not None or a.in_loop:
                raise TritonError(f"第 {a.line} 行对标志指针 {a.ptr} 的写入不能带掩码，也不能写在循环里")
            if _int_literal(a.value) is None:
                raise TritonError(f"第 {a.line} 行对标志指针 {a.ptr} 的写入值必须是整数常量")
            form = _flag_form(ctx, a.offset)
            if form is None or form[1] not in (0, 1):
                raise TritonError(f"第 {a.line} 行置位的标志地址 {a.offset} 只支持 <程序号> * <常数> + <常数>，"
                                  f"或再加一个 <lane 下标>")
            releases.append((a, form, a.ordering))
    return waits, releases
