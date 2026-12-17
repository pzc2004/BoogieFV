"""调度器：在触发数据上执行逐 lane 过程，把并发顺序固定下来。

Triton 内核的并发单位是 (pid, lane)：每个 lane 把逐 lane 过程执行一遍，读写同一块内存。
真实的 GPU 上这些 lane 的交错顺序不可控；这里把它们排成确定的序列：

- sequential：按 (pid, lane) 字典序逐个执行到底；
- reverse：同一批 lane 按相反顺序逐个执行到底；
- interleaved：所有 lane 轮流各走一步（每步 = 一次读内存或写内存；tl.atomic_add 的
  读-改-写算一步），于是"两个 lane 都读到了旧值"这类交错也能重现；
- 自定义：触发数据里的 order 给出 (pid, lane) 的列表（可带内核名），三种调度都只在
  这批 lane 上进行。

同一份触发数据换一种调度再跑一遍，最终内存不同就说明结果依赖调度顺序（数据竞争）。
多个内核时按 launch: 声明的阶段依次进行，阶段内的内核一起调度。

tl.debug_barrier() 只同步同一个程序（block）里的 lane：同一个程序的 lane 都到齐才一起
进入下一段，别的程序不受影响。
"""

import math
import re
from dataclasses import dataclass, field, replace
from fractions import Fraction

from .ast_nodes import And, Assign, BitsEq, Cmp, Havoc, If, Imp, Not, Select, Var, While
from .boogie_parser import BoogieParser, parse_boogie
from .f32 import _f32
from .interp import Interpreter, Map, StepLimit, Unsupported, _same

SCHEDULES = ("sequential", "reverse", "interleaved")


class ScheduleError(Exception):
    """触发数据或调度说明有问题。"""


@dataclass
class Run:
    """一次按固定调度执行的结果。"""
    state: dict                      # 最终状态：Triton 是 {"mem": …, "memf": …}，Python 是入口过程的环境
    failures: list = field(default_factory=list)    # [Failure]，unit 字段标明是哪个 lane
    unknown: list = field(default_factory=list)     # 解释不了、因而没有检查的规约
    steps: int = 0
    diverged: bool = False           # 步数超限（不终止）


def _float_value(v):
    """触发数据里的 f32 值：数字按 f32 就近舍入；"inf" / "-inf" / "nan" 原样。"""
    if isinstance(v, str):
        text = v.strip().lower()
        if text in ("inf", "+inf", "-inf", "nan"):
            return float(text)
        v = float(v)
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return v
    return _f32(Fraction(v))


def _typed(v, ty: str):
    if ty == "f32":
        return _float_value(v)
    if ty == "bool":
        return bool(v)
    return int(v)


def _lookup(trigger: dict, section: str, kernel: str, name: str):
    """触发数据里的一个名字：多内核时可以写成 "<内核名>.<参数名>"。"""
    table = trigger.get(section, {})
    for key in (f"{kernel}.{name}", name):
        if key in table:
            return table[key]
    return None


def _initial_memory(programs: dict, trigger: dict) -> dict:
    """按触发数据里的 buffers 搭出初始内存：{"mem": Map, "memf": Map}。"""
    dtypes = {}
    for kernel, prog in programs.items():
        for ptr, ty in prog.spec.get("dtype", {}).items():
            if ty == "f32":
                dtypes[(kernel, ptr)] = dtypes[ptr] = "f32"
    entries = {"mem": {}, "memf": {}}
    for key, spec in trigger.get("buffers", {}).items():
        kernel, _, ptr = key.rpartition(".")
        ty = dtypes.get((kernel, ptr)) or dtypes.get(ptr) or "int"
        if "base" not in spec:
            raise ScheduleError(f"缓冲区 {key} 缺少 base（起始地址）")
        base = int(spec["base"])
        init = spec.get("init", "zeros")
        if init == "zeros":
            values = []
        elif init == "iota":
            values = list(range(int(spec.get("size", 0))))
        elif init == "ones":
            values = [1] * int(spec.get("size", 0))
        elif isinstance(init, list):
            values = init
        else:
            raise ScheduleError(f"缓冲区 {key} 的 init 只能是 zeros / iota / ones 或一个列表")
        if "size" in spec and len(values) > int(spec["size"]):
            raise ScheduleError(f"缓冲区 {key} 的初值比 size 长")
        for i, v in enumerate(values):
            entries["memf" if ty == "f32" else "mem"][base + i] = _typed(v, ty)
    return {"mem": Map("int", 0, entries["mem"]),
            "memf": Map("f32", Fraction(0), entries["memf"])}


def _units(kernel: str, prog: dict, trigger: dict) -> list:
    """一个内核的全部 (pid, lane) 元组，按 (pid0, pid1, lane0, lane1) 的字典序。"""
    grid = prog.grids.get(f"{kernel}_lane", {})
    counts = []
    for axis in (0, 1):
        programs = int(trigger.get("grid", {}).get(f"n_programs{axis}", 1))
        bound = grid.get(f"__lane{axis}")
        if bound is None:
            lanes = 1
        elif bound.isdigit():
            lanes = int(bound)
        else:
            raise ScheduleError(f"内核 {kernel} 的 lane 上界 {bound} 不是常数")
        counts.append((programs, lanes))
    (p0, l0), (p1, l1) = counts
    return [(kernel, (a, c, b, d)) for a in range(p0) for b in range(p1)
            for c in range(l0) for d in range(l1)]


def _parse_unit(item, kernels: list):
    """order 里的一项：[pid0, lane0]、[pid0, lane0, pid1, lane1] 或 [内核名, pid0, lane0, …]。"""
    if not isinstance(item, list) or not item:
        raise ScheduleError("order 的每一项是 [pid0, lane0] 或 [内核名, pid0, lane0]")
    if isinstance(item[0], str):
        if item[0] not in kernels:
            raise ScheduleError(f"order 引用了没有定义的内核 {item[0]}")
        kernel, unit = item[0], tuple(int(v) for v in item[1:])
    else:
        if len(kernels) != 1:
            raise ScheduleError("多个内核时 order 的每一项要写明内核名")
        kernel, unit = kernels[0], tuple(int(v) for v in item)
    if len(unit) not in (2, 4):
        raise ScheduleError("order 的每一项是 [pid0, lane0] 或 [pid0, lane0, pid1, lane1]")
    return kernel, unit + (0,) * (4 - len(unit))   # 一维内核的 pid1 / lane1 补 0


def _lane_args(proc, kernel: str, unit: tuple, trigger: dict, memory: dict, initial: dict) -> dict:
    args = {}
    for name, ty in proc.params:
        if name.startswith("__pid") or name.startswith("__lane"):
            axis = int(name[-1])
            args[name] = unit[2 * axis + (1 if name.startswith("__lane") else 0)]
        elif name.startswith("n_programs"):
            args[name] = int(trigger.get("grid", {}).get(name, 1))
        elif ty.startswith("["):
            # mem / memf 是当前内存；mem__old / mem_r 及其 f32 版本是入口时的内存。
            # 带 barrier 的内核每段各有一张图（mem0 / mem1 …，以及各段的快照）：一开始都是
            # 入口时的内存，到了 barrier 再由调度器换成上一段所有 lane 写完的内存
            base = "memf" if name.startswith("memf") else "mem"
            args[name] = initial[base]
        else:
            scalar = _lookup(trigger, "args", kernel, name)
            buffer = _lookup(trigger, "buffers", kernel, name)
            if scalar is not None:
                args[name] = _typed(scalar, ty)
            elif buffer is not None:
                args[name] = int(buffer["base"])
            else:
                raise ScheduleError(f"触发数据里缺少 {kernel} 的参数 {name}（args 或 buffers）")
    return args


def _conjuncts(b) -> list:
    return _conjuncts(b.left) + _conjuncts(b.right) if isinstance(b, And) else [b]


def _has_not(b) -> bool:
    """前件里有没有"被掩码屏蔽"（!(mask)），可以与"落在声明范围内"合取。"""
    return isinstance(b, Not) or (isinstance(b, And) and (_has_not(b.left) or _has_not(b.right)))


def _is_frame(b) -> bool:
    """是不是 frame 条件："被掩码屏蔽的地址没被改过"
    （!(mask) ==> mem[a] == mem__old[a]，或 !(mask) && 范围内 ==> …）。"""
    if not isinstance(b, Imp) or not _has_not(b.left):
        return False
    if isinstance(b.right, Cmp) and b.right.op == "==":
        now, before = b.right.left, b.right.right
    elif isinstance(b.right, BitsEq):
        now, before = b.right.left, b.right.right
    else:
        return False

    def reads(e, suffix):
        return isinstance(e, Select) and isinstance(e.map, Var) and e.map.name.endswith(suffix)
    return ((reads(now, "mem") or reads(now, "memf")) and reads(before, "__old")) or \
           (reads(now, "__old") and (reads(before, "mem") or reads(before, "memf")))


def _without_frames(ensures):
    """去掉逐 lane 过程后条件里的 frame 条件。

    那一条是相对入口内存说的"这个 lane 没有改这个地址"；重放时别的 lane 可能合法地写过
    同一个地址，所以它不是逐 lane 的运行时检查。其余的后条件在每个 lane 执行完的那一刻
    都应该成立，与调度无关。
    """
    if ensures is None:
        return None
    items = [b for b in _conjuncts(ensures) if not _is_frame(b)]
    if not items:
        return None
    result = items[0]
    for item in items[1:]:
        result = And(result, item)
    return result


def _map_index(name: str) -> int:
    """内存图名字 mem / mem0 / memf1 …（以及它们的快照 mem0__old、视图 mem0_r）里的段号。"""
    return int(re.fullmatch(r"memf?(\d*)(__old|_r)?", name).group(1) or 0)


class _Lane:
    """一个 (pid, lane)：逐 lane 过程的协程，停在每次访存之前。"""

    def __init__(self, interp, proc, kernel, unit, args, initial):
        self.interp, self.proc, self.kernel, self.unit = interp, proc, kernel, unit
        self.env = dict(args)
        # 前条件说的是"入口时的内存"，所以在初始内存上检查（mem == mem__old 这类建模前提自然成立）
        self.requires_env = dict(args)
        for name in ("mem", "memf"):
            if name in args:
                self.requires_env[name] = initial[name]
        for view, name in (("mem_r", "mem"), ("memf_r", "memf")):
            if view in args:
                self.requires_env[view] = initial[name]
        self.gen = interp.run_steps(proc, args, self.requires_env, env=self.env)
        self.done = False
        self.outcome = None
        self.pending = None    # 停在哪个访存之前：(读 / 写, 图的名字, 地址)；没开始或已结束时为 None
        # 各段的内存图 mem0 / mem1 …（没有 barrier 时就是 mem / memf）每一步都与共享内存同步；
        # 各段的快照（mem{k}__old、视图 mem{k}_r）与入口内存不参与同步
        self.live = sorted(name for name in self.env if re.fullmatch(r"memf?\d*", name))
        self.blocked = False   # 停在了 barrier 上，等同一个程序的其他 lane
        self.seg = 0           # 已经过了几个 barrier
        self.seen = {}         # 访存过的 (图, 地址) -> 当时看到的值；barrier 时并入下一段的图

    def advance(self, memory: dict):
        """走一步：做完当前这次访存，停在下一次访存之前；没有下一次就执行完。

        共享内存先同步进来，写完再同步出去。
        """
        previous = self.pending
        kept = dict(memory)
        for name in self.live:
            self.env[name] = memory[name]
        try:
            self.pending = next(self.gen)
        except StopIteration as stop:
            self.done = True
            self.outcome = stop.value
            self.pending = None
        if previous is not None and previous[0] in ("load", "store") and previous[1] in self.live:
            # 刚做完的这次访存看到的值：barrier 时本程序在下一段的图里接着用这一份
            self.seen[(previous[1], previous[2])] = self.env[previous[1]].get(previous[2])
        for name in self.live:
            memory[name] = self.env[name]
        for dst, src in self.interp.copies:
            # 逐 lane 过程里的整张图复制都撤掉：调度器按"本程序见过的地址"处理图的切换，
            # 不整张复制（别的 lane 可能正在往目标图里写）
            memory[dst] = self.env[dst] = kept[dst]
            if dst in self.live and _map_index(dst) < _map_index(src):
                # 分支或循环体结束：并回上一张图，本 lane 接着用这一张
                self.seg = _map_index(dst)
        self.interp.copies.clear()


def _program(lane):
    """lane 属于哪个程序（block）：同一个内核、同一个 (pid0, pid1)。"""
    return lane.kernel, lane.unit[0], lane.unit[2]


def _open_barrier(lanes, memory: dict):
    """同一个程序的 lane 都停在了同一个 barrier 上：把本程序在这一段看到的内存交给下一段。

    带 barrier 的内核里，每个 lane 在第 k 段读写 mem{k}；barrier 之后改用 mem{k+1}。
    tl.debug_barrier() 只同步同一个程序（block）里的 lane：别的程序可能还在第 k 段，也可能
    已经进了第 k+1 段。所以这里只把本程序各 lane 在第 k 段访存过的地址（读到的、写下的值）
    并进 mem{k+1}，别的程序在第 k 段的写入不带过去；各段的快照（mem{k+1}__old）与视图也一并更新。
    """
    k = lanes[0].seg
    for base in ("mem", "memf"):
        cur, nxt = f"{base}{k}", f"{base}{k + 1}"
        if nxt not in memory:
            continue
        # 本程序在第 k 段访存过的地址：第 k 段现在的值并进第 k+1 段。分支、循环里临时用过
        # 第 k+1 段的图又并回去的那些地址（seen 里记着图名）已经在第 k+1 段里，不用再并
        for lane in lanes:
            for name, addr in lane.seen:
                if name == cur:
                    memory[nxt] = memory[nxt].put(addr, memory[cur].get(addr))
        for suffix in ("__old", "_r"):
            if f"{nxt}{suffix}" in memory:
                memory[f"{nxt}{suffix}"] = memory[nxt]
                for lane in lanes:
                    if f"{nxt}{suffix}" in lane.env:
                        lane.env[f"{nxt}{suffix}"] = memory[nxt]
    for lane in lanes:
        # 第 k 段的访存已经并入第 k+1 段；第 k+1 段的访存留在 seen 里，留给下一个 barrier
        lane.seen = {key: value for key, value in lane.seen.items()
                     if key[0] not in (f"mem{k}", f"memf{k}")}
        lane.seg += 1
        lane.blocked = False


def _run_lanes(active, memory: dict, schedule: str):
    """按给定的调度把一批 lane 跑完；遇到 barrier 时等同一个程序的所有 lane 都到齐再一起继续。"""
    def step(lane):
        lane.advance(memory)
        if lane.pending is not None and lane.pending[0] == "barrier":
            lane.blocked = True

    while True:
        remaining = [lane for lane in active if not lane.done]
        if not remaining:
            return
        groups = {}
        for lane in remaining:
            groups.setdefault(_program(lane), []).append(lane)
        waiting = [group for group in groups.values() if all(lane.blocked for lane in group)]
        if waiting:
            for group in waiting:
                _open_barrier(group, memory)
            continue
        stepped = False
        for lane in remaining:
            if lane.blocked:
                continue
            step(lane)
            stepped = True
            if schedule != "interleaved":
                break   # 逐个执行到底：一次只推进一个 lane
        if not stepped:
            raise ScheduleError("有 lane 已经结束，同一个程序的其他 lane 却还停在 barrier 上"
                                "（barrier 只能在内核体顶层，不应该发生）")


def _restore_atomic_reads(proc, reads):
    """逐 lane 过程里原子操作返回的旧值是 havoc（验证时无约束）；重放时换成当时内存里的值。"""
    if not reads:
        return
    table = {tmp: (mem, BoogieParser(index).parse_aexpr()) for tmp, mem, index in reads}

    def walk(stmts):
        for i, stmt in enumerate(stmts):
            if isinstance(stmt, Havoc) and stmt.var in table:
                mem, index = table[stmt.var]
                stmts[i] = Assign(stmt.var, Select(Var(mem), index), stmt.line)
            elif isinstance(stmt, If):
                walk(stmt.then_body)
                walk(stmt.else_body)
            elif isinstance(stmt, While):
                walk(stmt.body)

    walk(proc.body)


def _prepare(source: str, trigger: dict, step_limit: int):
    """翻译内核、搭好初始内存。返回 (各内核的逐 lane 过程与解释器, 程序, 内核名, 模块规约, 初始内存)。"""
    from .triton import translate_kernels
    programs, module = translate_kernels(source)
    if not programs:
        raise ScheduleError("文件里没有内核")
    lanes = {}
    for kernel, prog in programs.items():
        lane_name = f"{kernel}_lane"
        if lane_name not in dict(prog.procedures):
            raise ScheduleError(f"内核 {kernel} 没有逐 lane 过程")
        parsed = parse_boogie(dict(prog.procedures)[lane_name])
        proc = next(p for p in parsed.procedures if p.name == lane_name)
        proc = replace(proc, ensures=_without_frames(proc.ensures))
        _restore_atomic_reads(proc, prog.atomic_reads.get(lane_name, ()))
        interp = Interpreter(parsed, step_limit, prog.atomic_lines.get(lane_name, ()))
        lanes[kernel] = (interp, proc, prog)
    memory = _initial_memory(programs, trigger)
    initial = dict(memory)
    for interp, proc, _prog in lanes.values():
        for name, ty in proc.params:
            if ty.startswith("["):
                base = "memf" if name.startswith("memf") else "mem"
                memory.setdefault(name, initial[base])
    return lanes, programs, list(programs), module, memory, initial


def run_triton(source: str, trigger: dict, schedule: str = "sequential",
               step_limit: int = 200000) -> Run:
    """在触发数据上按给定调度执行 Triton 内核的全部 lane。"""
    if schedule not in SCHEDULES:
        raise ScheduleError(f"未知的调度 {schedule}，可选：{', '.join(SCHEDULES)}")
    lanes, programs, kernels, module, memory, initial = _prepare(source, trigger, step_limit)
    phases = module["launch"] or [kernels]
    if "order" in trigger:
        order = [_parse_unit(item, kernels) for item in trigger["order"]]
        phases = [[kernel for kernel, _ in order]]
    else:
        order = None
    run = Run(state={})
    steps = 0
    try:
        for phase in phases:
            units = order if order is not None else \
                [unit for kernel in phase for unit in _units(kernel, programs[kernel], trigger)]
            if schedule == "reverse":
                units = list(reversed(units))
            active = [_Lane(lanes[kernel][0], lanes[kernel][1], kernel, unit,
                            _lane_args(lanes[kernel][1], kernel, unit, trigger, memory, initial),
                            initial)
                      for kernel, unit in units]
            _run_lanes(active, memory, schedule)
            for lane in active:
                if lane.outcome is None:
                    continue
                for failure in lane.outcome.failures:
                    failure.unit = (lane.kernel, lane.unit)
                    run.failures.append(failure)
                run.unknown += lane.outcome.unknown
            steps = max(lane.interp.steps for lane in active) if active else 0
    except StepLimit:
        run.diverged = True
    except Unsupported as e:
        run.unknown.append(f"执行中断：{e}")
    run.state = dict(memory)
    run.steps = steps
    return run


def run_python(source: str, trigger: dict, step_limit: int = 200000) -> Run:
    """在触发数据上执行 Python 子集程序的入口函数（最后一个顶层函数）。"""
    from .pyfront import translate_python
    program = translate_python(source)
    parsed = parse_boogie("\n\n".join(text for _, text in program.procedures))
    entry = parsed.procedures[-1]
    given = trigger.get("args", {})
    args = {}
    for name, ty in entry.params:
        if name.endswith("__len"):
            continue
        if name not in given:
            raise ScheduleError(f"触发数据里缺少参数 {name}")
        if ty.startswith("["):
            values = given[name]
            if not isinstance(values, list):
                raise ScheduleError(f"参数 {name} 是 list[int]，触发数据里要给出列表")
            args[name] = Map("int", 0, {i: int(v) for i, v in enumerate(values)})
            args[name + "__len"] = len(values)
        else:
            args[name] = _typed(given[name], ty)
    interp = Interpreter(parsed, step_limit)
    run = Run(state={})
    try:
        outcome = interp.run(entry, args)
    except StepLimit:
        run.diverged = True
        run.steps = interp.steps
        return run
    except Unsupported as e:
        run.unknown.append(f"执行中断：{e}")
        run.steps = interp.steps
        return run
    run.failures = outcome.failures
    run.unknown += outcome.unknown
    run.steps = interp.steps
    run.state = {name: outcome.env[name] for name, _ in entry.params + entry.returns}
    return run


def replay(frontend: str, source: str, trigger: dict, step_limit: int = 200000) -> dict:
    """在触发数据上按每种调度各执行一遍，返回 {调度名: Run}。"""
    if frontend == "python":
        return {"sequential": run_python(source, trigger, step_limit)}
    return {name: run_triton(source, trigger, name, step_limit) for name in SCHEDULES}


SNAPSHOT = re.compile(r"memf?\d*(__old|_r)|mem__entry")


def observable(state: dict) -> dict:
    """最终状态里属于程序本身的部分。

    带 barrier 的内核里，各段的快照（mem{k}__old）、视图（mem{k}_r）和入口内存 mem__entry 记的是
    "某个时刻看到的内存"，随调度不同而不同，不算最终状态；各段的内存图 mem{k} 才是。
    """
    return {name: value for name, value in state.items() if not SNAPSHOT.fullmatch(name)}


def same_state(a: dict, b: dict) -> bool:
    """两份最终状态是否相同（f32 按位比较，NaN 与自身相同）。"""
    a, b = observable(a), observable(b)
    return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
