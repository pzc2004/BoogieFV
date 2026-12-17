"""有界模型检测：对逐 lane 过程穷举交错（DPOR），列出所有可能的最终内存。

schedule.py 按固定的三种调度各跑一遍；这里反过来：把每个 lane 当成协程，每次访存之前
都可以让给别的 lane，用动态偏序约简（DPOR，Flanagan & Godefroid 2005）只探索可能产生
不同结果的交错。两次访存"相关"当且仅当它们访问同一个地址、且至少一个是写：无关的两次访存谁先谁后
不影响结果，所以只探索一种顺序。带 barrier 的内核各段各用一张图（mem0 / mem1 …），它们是
同一块内存在不同时刻的样子，所以跨段的访存也算相关；快照与视图（mem{k}__old、mem{k}_r）
是每个程序自己看到的旧值，不算。

这是无状态模型检测：每条要探索的执行都从头重放一遍，所以规模只能很小（几个 lane、
每条 lane 几次访存）。它回答"可能发生什么"，和验证器回答的"一定不会发生什么"互补：
验证器证明没有冲突访问；穷举把剩下的可能列出来，比如原子操作的返回值到底有几种。
"""
import re
from dataclasses import dataclass, field

from .interp import Map, StepLimit, Unsupported
from .schedule import (_Lane, _lane_args, _open_barrier, _parse_unit, _prepare, _units,
                      observable)

DEFAULT_LANES = 4


@dataclass
class Exploration:
    """一次穷举的结果。"""
    lanes: list = field(default_factory=list)       # 参与的 (内核名, (pid0, lane0, pid1, lane1))
    states: list = field(default_factory=list)      # 互不相同的最终内存，按首次出现的顺序
    failures: list = field(default_factory=list)    # 出现过的断言 / 规约失败（去重）
    executions: int = 0                             # 走到头的执行条数
    explored: int = 0                               # 重放过的前缀数（含没走到头的）
    complete: bool = True                           # 是否穷尽了所有相关交错


def _dependent(a, b) -> bool:
    """两次访存是否相关：同一个地址，且至少一个是写。"""
    live = lambda name: re.fullmatch(r"memf?\d*", name)   # noqa: E731
    return (live(a[1]) and live(b[1]) and a[2] == b[2] and "store" in (a[0], b[0]))


def state_key(state: dict):
    """最终状态的去重键（各段的快照、视图和入口内存不算，见 schedule.observable）。"""
    state = observable(state)

    def freeze(value):
        if isinstance(value, Map):
            return ("map", value.value_type, repr(value.default),
                    tuple(sorted((k, repr(v)) for k, v in value.entries.items())))
        return repr(value)
    return tuple(sorted((name, freeze(value)) for name, value in state.items()))


def explore_triton(source: str, trigger: dict, lanes=None, max_explored: int = 2000,
                   reduce: bool = True, step_limit: int = 200000) -> Exploration:
    """穷举给定 lane 之间的交错。

    lanes 的每一项是 [pid0, lane0]、[pid0, lane0, pid1, lane1] 或 [内核名, pid0, lane0, …]；
    缺省用触发数据里的 explore 或 order，再没有就取第一个内核的前几个 lane。
    reduce=False 时不约简，枚举全部交错（用来检验约简没有漏掉结果）。
    max_explored 是重放次数的上限：到了上限就停，complete 变成 False。
    """
    info, programs, kernels, _module, memory0, initial = _prepare(source, trigger, step_limit)
    if lanes is None:
        lanes = trigger.get("explore") or trigger.get("order")
    if lanes is None:
        units = _units(kernels[0], programs[kernels[0]], trigger)[:DEFAULT_LANES]
    else:
        units = [_parse_unit(item, kernels) for item in lanes]
    result = Exploration(lanes=units)
    backtrack, done, snapshots = {}, {}, {}
    seen_states, seen_failures = set(), set()

    def advance(lane, memory):
        try:
            lane.advance(memory)
        except (StepLimit, Unsupported) as e:
            lane.done, lane.pending, lane.error = True, None, str(e)
            return
        if lane.pending is not None and lane.pending[0] == "barrier":
            lane.blocked = True

    def open_barriers(active, memory):
        """同一个程序的 lane 都停在 barrier 上时打开它（别的程序不受影响），并让这些 lane 走到
        下一段的第一次访存之前（这一步没有任何内存效果）。"""
        while True:
            groups = {}
            for lane in active:
                if not lane.done:
                    groups.setdefault((lane.kernel, lane.unit[0], lane.unit[2]), []).append(lane)
            waiting = [group for group in groups.values() if all(lane.blocked for lane in group)]
            if not waiting:
                return
            for group in waiting:
                _open_barrier(group, memory)
                for lane in group:
                    advance(lane, memory)

    def replay(seq):
        """从头重放一条执行前缀。返回 (各 lane, 内存, 沿途每个前缀之后各 lane 停在哪个访存前)。"""
        memory = dict(memory0)
        for interp, _proc, _prog in info.values():
            interp.steps = 0     # 每条执行都从头重放，解释器的步数预算也要从头算
        active = [_Lane(info[kernel][0], info[kernel][1], kernel, unit,
                        _lane_args(info[kernel][1], kernel, unit, trigger, memory, initial), initial)
                  for kernel, unit in units]
        for lane in active:
            advance(lane, memory)   # 走到第一次访存之前：到这一步为止还没有任何内存效果
        snaps = []
        for t in seq:
            open_barriers(active, memory)
            snaps.append({i: lane.pending for i, lane in enumerate(active)
                          if not lane.done and not lane.blocked})
            advance(active[t], memory)
        open_barriers(active, memory)
        snaps.append({i: lane.pending for i, lane in enumerate(active)
                      if not lane.done and not lane.blocked})
        return active, memory, snaps

    def record(active, memory):
        key = state_key(memory)
        if key not in seen_states:
            seen_states.add(key)
            result.states.append(dict(memory))
        for lane in active:
            for failure in lane.outcome.failures if lane.outcome else []:
                failure.unit = (lane.kernel, lane.unit)
                if (failure.kind, failure.line, failure.unit) not in seen_failures:
                    seen_failures.add((failure.kind, failure.line, failure.unit))
                    result.failures.append(failure)

    def explore(seq):
        if result.explored >= max_explored:
            result.complete = False
            return
        result.explored += 1
        active, memory, snaps = replay(seq)
        snapshots[seq] = snaps
        enabled = snaps[-1]
        if not enabled:
            result.executions += 1
            record(active, memory)
            return
        backtrack.setdefault(seq, {min(enabled)} if reduce else set(enabled))
        while result.complete:
            todo = backtrack[seq] - done.get(seq, set())
            if not todo:
                break
            t = min(todo)
            done.setdefault(seq, set()).add(t)
            if t not in enabled:
                continue   # 这个 lane 此刻停在自己的 barrier 上（或者已经结束），排不到它
            child = seq + (t,)
            explore(child)
            if not result.complete:
                break
            # DPOR：这条执行走完后，回头看它的每个前缀 p。设 p 之后紧接着走的是 lane u 的
            # 事件 e；这条执行里 u 之后的每个 lane v，只要它后面有事件与 e 相关（访问同一
            # 地址且至少一个是写），v 就要补进 p 的回溯集合：让 v 先走，可能得到不同的结果。
            snaps = snapshots[child]
            for i in range(len(child)):
                p, u = child[:i], child[i]
                for j in range(i + 1, len(child)):
                    v = child[j]
                    if v not in backtrack[p] and _dependent(snaps[i][u], snaps[j][v]):
                        backtrack[p].add(v)

    explore(())
    return result
