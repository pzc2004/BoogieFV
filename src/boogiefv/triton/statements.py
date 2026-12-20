"""Translator 的语句部分：赋值、tl.store、循环、分支、自动补全的循环不变式。"""

import ast
import re
from .model import Access
from .model import BIN_OPS
from .model import TritonError
from .model import Wait
from .syntax import _assigned_names
from .syntax import _broadcast
from .syntax import _func_name
from .syntax import _loop_header
from .syntax import _parse_expr


ATOMIC_CALLS = ("tl.atomic_add", "tl.atomic_max", "tl.atomic_min",
                "tl.atomic_xchg", "tl.atomic_cas")


class Statements:
    """语句的翻译：赋值、写入、循环、分支。
    """

    def assign(self, name, value):
        if self.frozen:
            return
        self.last_support = None
        if (isinstance(value, ast.Call) and _func_name(value.func) in ATOMIC_CALLS) \
                or any(isinstance(n, ast.Name) and n.id in self.tainted for n in ast.walk(value)):
            self.tainted.add(name)   # 原子操作的返回值及其派生值不能进规约
        if self.is_bool(value):
            self._assign_bool(name, value)
        else:
            self._assign_arith(name, value)

    def _assign_bool(self, name, value):
        """布尔 tile：用 0/1 整数表示，同时记下它的定义式。"""
        text, shape = self.eval_bool(value)
        if self.frozen:   # 求值时遇到了第一次读内存：这个变量不算"读内存之前"能算出来的
            return
        if not self.uniform(text):
            self.nonuniform.add(name)
        self.support[name] = self.expr_support(text, value)
        if self.inline:
            self.env[name] = (text, "formula", shape)
            return
        self.track_pure(name, text, "flag", shape)
        self.declare(name)
        self.emit(f"if ({text}) {{ {name} := 1; }} else {{ {name} := 0; }}")
        self.env[name] = (name, "flag", shape)
        self.trace.append(("assign", name, text, "flag"))
        self.defs[name] = (text, "flag")
        self.inline_env[name] = (self.inline_text(value, True), shape)

    def _assign_arith(self, name, value):
        """算术值：记下它依赖哪些网格变量（冗余写入的判定要用）。"""
        text, shape = self.eval_arith(value)
        if self.frozen:
            return
        if not self.uniform(text):
            self.nonuniform.add(name)
        from_load = isinstance(value, ast.Call) and _func_name(value.func) == "tl.load" \
            and self.accesses and self.accesses[-1].kind == "load"
        if from_load:
            self.loads[name] = (self.accesses[-1].ptr, value.args[0],
                                self.keyword(value, "mask"), shape)
            self.load_segs[name] = self.seg
            self.support[name] = self.access_support(self.accesses[-1])
        else:
            self.loads.pop(name, None)
            if self.last_support is not None:
                self.support[name] = set(self.last_support)   # tl.max / tl.min：与被归约的 lane 无关
            else:
                self.support[name] = self.expr_support(text, value)
        ty = "f32" if self.is_float(value) else "int"
        if self.inline:
            self.env[name] = (text, ty, shape)
            return
        self.track_pure(name, text, ty, shape)
        self.declare(name, ty)
        self.emit(f"{name} := {text};")
        self.env[name] = (name, ty, shape)
        self.trace.append(("assign", name, text, ty))
        self.defs[name] = (text, ty)
        self.inline_env[name] = (self.inline_text(value), shape)

    def store(self, call):
        if self.frozen:
            return
        if len(call.args) < 2:
            raise TritonError("tl.store 需要 (指针, 值)")
        ptr, index, index_shape, offset, peer = self.pointer_expr_peer(call.args[0])
        if ptr in self.locks:
            raise TritonError(f"锁指针 {ptr} 不能用 tl.store 写：释放锁写成 tl.atomic_xchg(锁, 0, sem=\"release\")")
        value_node = call.args[1]
        value, value_shape = self.eval_arith(value_node)
        if self.dtypes.get(ptr) == "f32" and not self.is_float(value_node):
            value = self.promote(value_node)
        elif self.dtypes.get(ptr) != "f32" and self.is_float(value_node):
            raise TritonError(f"不能把浮点值写入 int 指针 {ptr}（用 dtype: {ptr} = f32 声明为浮点指针）")
        if not index_shape and value_shape:
            index_shape = value_shape   # 标量地址配 tile 值：地址广播成 tile，每个 lane 写同一个地址
        _broadcast(value_shape, index_shape)
        mask, mask_shape = self.eval_mask(self.keyword(call, "mask"), index_shape)
        if ptr in self.loop_loads:
            raise TritonError(f"循环体内读取了 {ptr}，循环外又写入 {ptr}，无法生成读写独立旁条件")
        if isinstance(value_node, ast.Name) and value_node.id in self.support:
            support = set(self.support[value_node.id])
        else:
            support = self.expr_support(value, value_node)
        acc = Access("store", ptr, index, mask, self.src_line,
                     tuple(self.path_conds), offset, frozenset(support), seg=self.seg)
        acc.value = value
        acc.in_loop = bool(self.loop_names or self.loop_vars)
        acc.mask_node = self.keyword(call, "mask")
        acc.cs = self.lock_depth > 0
        acc.peer = peer
        self.store_paths[id(acc)] = list(self.path_stores)
        if not self.inline:
            self.store_states[id(acc)] = (dict(self.inv_defs), set(self.inv_bad), set(self.locals),
                                          set(self.loop_vars))
            self.store_positions[id(acc)] = self.base + len(self.stmts)   # 整段代码里的位置
        support |= self.access_support(acc)
        acc.support = frozenset(support)
        self.accesses.append(acc)
        self.path_stores.append(acc)
        if self.nested == 0:
            self.top_stores.add(id(acc))
        if self.inline:
            self.inline_stores += 1
            return
        self.bounds_assert(ptr, index, mask)
        if mask is None:
            self.emit(f"{self.peer_mem(ptr, peer)}[{index}] := {value};")
            self.trace.append(("store", self.peer_mem(ptr, peer), index, value))
        else:
            self.emit(f"if ({mask}) {{ {self.peer_mem(ptr, peer)}[{index}] := {value}; }}")
            self.trace.append(("if", mask, [("store", self.peer_mem(ptr, peer), index, value)], []))
        if self.segmented and self.nested and mask is not None:
            # 分支或循环里的写入：frame 条件就在写入处断言（之后的语句可能改写同一张图）
            self.emit(f"assert {self.frame(acc)};")
            self.framed.add(id(acc))

    def block_stmts(self, stmts, close=None):
        """翻译一块语句。close 给出时，块结束时把块里临时用的内存图并回这张图。"""
        saved, saved_trace, saved_base = self.stmts, self.trace, self.base
        saved_depth = self.lock_depth
        self.stmts, self.trace = [], []
        self.base = saved_base + len(saved)
        self.nested += 1
        try:
            for stmt in stmts:
                self.stmt(stmt)
            if close is not None:
                self.copy_back(close)
        finally:
            self.nested -= 1
            self.base = saved_base
        if self.lock_depth != saved_depth:
            raise TritonError("锁的获取和释放必须成对出现在同一块里")
        block, block_trace = self.stmts, self.trace
        self.stmts, self.trace = saved, saved_trace
        return block, block_trace

    def unchanged(self, a):
        """被掩码屏蔽的地址在这一段里没有被改过：f32 要比逐位相同（NaN 与自身 == 不成立）。"""
        now, before = f"{self.mem(a.ptr)}[{a.index}]", f"{self.old_mem(a.ptr)}[{a.index}]"
        if self.dtypes.get(a.ptr) == "f32":
            return f"samebits({now}, {before})"
        return f"({now} == {before})"

    def barrier(self, call):
        """tl.debug_barrier()：同步点，把内核切成两段。

        逐 lane 过程里：先 assert 这一段结束时的 barrier: 不变式（逐 lane 的那一份）和
        frame 条件，再发出 barrier; 语句，下一段换用下一张内存图。旁条件重放里只记下
        路径上经过了这个 barrier、段号加一。

        barrier 可以出现在内核体顶层、与 lane 无关的 if 分支里、循环次数与 lane 无关的循环
        里：同一个程序的所有 lane 走过的 barrier 序列相同。分支或循环体结束时，里面临时
        用的内存图并回进来之前的那张（copy_back）。
        """
        if call.args or call.keywords:
            raise TritonError("tl.debug_barrier 不带参数")
        if self.frozen:
            return
        if self.nested:
            for text in self.branch_conds + [t for bounds in self.loop_bounds for t in bounds]:
                if not self.uniform(text):
                    raise TritonError("分支或循环里的 tl.debug_barrier 要求分支条件、循环次数都与 lane 无关"
                                      "（同一个程序的所有 lane 走过的 barrier 序列相同）")
        k = self.barrier_ids.get(id(call))
        if k is None:
            raise TritonError("tl.debug_barrier 只能出现在内核体里")
        self.barrier_lines[k] = self.src_line
        if self.inline:
            self.path_barriers.append(k)
            self.seg += 1
            return
        state = (dict(self.inv_defs), set(self.inv_bad), set(self.locals), set(self.loop_vars))
        if self.barrier_specs is not None:
            if k >= len(self.barrier_specs):
                raise TritonError(f"第 {k + 1} 个 barrier 没有对应的 barrier: 行")
            text = self.invariant(self.barrier_specs[k], state)
            self.trace.append(("assert", "barrier", text, self.src_line))
            self.emit(f"assert {text};")
            for a in self.path_stores:
                if a.seg == self.seg and a.mask is not None and id(a) not in self.framed:
                    self.emit(f"assert {self.frame(a)};")
                    self.framed.add(id(a))
        # 下一段的图从当前这张接上：barrier 之后，这个 lane 看到的内存是它自己 barrier 之前
        # 写下的东西，加上抬升后的前提（同一个程序里别的 lane 写下的）
        self.copy_maps(self.seg + 1, self.seg, snapshot_now=True)
        self.emit("barrier;")
        self.barrier_positions[k] = self.base + len(self.stmts)
        self.barrier_segs[k] = self.seg
        self.barrier_stores[k] = [a for a in self.path_stores if a.seg == self.seg]
        self.barrier_guards[k] = list(self.branch_conds)
        self.barrier_states[k] = state
        self.seg += 1
        self.max_seg = max(self.max_seg, self.seg)

    def loop_type(self, name, body) -> str:
        """循环里赋值的变量类型：循环体里有一次赋的是 f32 就按 f32 声明。"""
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id == name and self.is_float(stmt.value):
                        return "f32"
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) \
                    and stmt.target.id == name:
                if self.is_float(stmt.value) or (name in self.env and self.env[name][1] == "f32"):
                    return "f32"
        return "int"

    def auto_invariants(self, loop_names: set, writes_mem: bool) -> list:
        """循环里一直成立、不用人写的事实：循环之前变量的定义式、前条件、布尔 tile 的 0/1 范围。

        loop_names 是循环体里会赋值的变量（含循环变量）；循环体写内存时，涉及内存的前条件
        （mem == mem__old）不再成立，换成 disjoint: 声明的区间不重叠。
        """
        def mentions(text):
            return bool(loop_names & set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)))

        out = []
        for name, (text, kind) in self.defs.items():
            if name in loop_names or mentions(text):
                continue
            if kind == "flag":
                out.append(f"((({text})) ==> (({name} == 1))) && ((({name} == 1)) ==> (({text})))")
            elif kind == "f32":
                out.append(f"samebits({name}, {text})")   # NaN 与自身 == 不成立，要比逐位相同
            else:
                out.append(f"({name} == {text})")
        out += [text for text in self.loop_preconditions()
                if not mentions(text)
                and not (writes_mem and re.search(r"\bmemf?\d*(__old|_r)?\b", text))]
        if writes_mem:
            out += self.disjoint_facts
        out += [f"({text} == 0 || {text} == 1)"
                for text, kind, _ in self.env.values() if kind == "flag"]
        return out

    def stmt(self, node):
        """一条语句：按类型分派到下面的 _stmt_* 方法。"""
        if self.frozen:
            return
        self.src_line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            return  # docstring
        if isinstance(node, ast.Assign):
            return self._stmt_assign(node)
        if isinstance(node, ast.AugAssign):
            return self._stmt_augassign(node)
        if isinstance(node, ast.For):
            return self._stmt_for(node)
        if isinstance(node, ast.While):
            return self._stmt_while(node)
        if isinstance(node, ast.If):
            return self._stmt_if(node, saved_depth=self.lock_depth)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            return self._stmt_call(node.value)
        if isinstance(node, ast.Pass):
            if not self.inline:
                self.emit("skip;")
            return
        raise TritonError(f"不支持的语句 {type(node).__name__}")

    def _stmt_assign(self, node):
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise TritonError("只支持给单个变量赋值")
        self.assign(node.targets[0].id, node.value)

    def _stmt_augassign(self, node):
        if not isinstance(node.target, ast.Name):
            raise TritonError("只支持对单个变量做增量赋值")
        op = BIN_OPS.get(type(node.op))
        if op is None:
            raise TritonError(f"不支持的增量运算符 {type(node.op).__name__}")
        self.assign(node.target.id, ast.BinOp(left=node.target, op=node.op, right=node.value))

    def _stmt_for(self, node):
        """for k in range(...)：翻译成带不变式的 while；内联重放时只走一遍循环体。"""
        var, lo, hi, step = _loop_header(node, self.consts)
        assigned = _assigned_names(node.body)
        if var in assigned:
            raise TritonError(f"循环变量 {var} 不能在循环体里赋值")
        if self.inline:
            # 旁条件只重放一遍循环体：循环里地址随迭代变化的读取不参与旁条件，
            # 循环里的写入要求地址和掩码与迭代无关；循环里赋值的变量之后不能用。
            self.poisoned |= set(assigned) | {var}
            self.env[var] = (var, "int", ())   # 循环变量在内联重放里只是一个符号名
            self.loop_names.append(set(assigned) | {var})
            self.loop_vars.append(var)
            self.loop_bounds.append((self.arith(lo), self.arith(hi)))
            self.nested += 1
            try:
                for inner_stmt in node.body:
                    self.stmt(inner_stmt)
            finally:
                self.nested -= 1
                self.loop_bounds.pop()
                self.loop_vars.pop()
                self.loop_names.pop()
            return
        hints = [text for name, text in self.invariants
                 if name == var or (name is None and self.single_loop)]
        if not hints:
            raise TritonError(f"循环 {var} 必须提供 invariant: 提示（循环不变式）")
        for name in assigned + [var]:
            if name in self.params:
                raise TritonError(f"不能给参数 {name} 赋值")
            self.declare(name, self.loop_type(name, node.body))   # 在循环之前声明，出了循环体仍然可见
        lo_text, hi_text = self.arith(lo), self.arith(hi)
        for name in assigned + [var]:
            if re.search(r"\b" + re.escape(name) + r"\b", lo_text + " " + hi_text):
                raise TritonError(f"range 的边界不能依赖循环里会变的量 {name}")
        self.emit(f"{var} := {lo_text};")
        self.env[var] = (var, "int", ())   # 不变式里可以引用循环变量
        self.spec_mode = True
        try:
            inv_texts = [self.boolean(_parse_expr(text)) for text in hints]
        finally:
            self.spec_mode = False
        loop_names = set(assigned) | {var}

        def mentions_loop(text):
            return bool(loop_names & set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)))

        writes_mem = any(isinstance(n, ast.Call) and _func_name(n.func) in ("tl.store",) + ATOMIC_CALLS
                         for n in ast.walk(ast.Module(body=node.body, type_ignores=[])))
        inv_texts += self.auto_invariants(loop_names, writes_mem)
        self.emit(f"while ({var} < {hi_text})")
        for text in inv_texts:
            self.emit(f"  invariant {text};")
        self.emit("{")
        saved = self.seg
        self.loop_vars.append(var)
        self.loop_bounds.append((lo_text, hi_text))
        try:
            body_stmts, body_trace = self.block_stmts(node.body, close=saved)
        finally:
            self.loop_bounds.pop()
            self.loop_vars.pop()
        self.stmts += body_stmts
        self.trace.append(("loop", var, hi_text, str(step), body_trace))
        self.src_line = node.lineno
        self.emit(f"  {var} := {var} + {step};")
        self.emit("}")

    @staticmethod
    def _wait_value(node):
        """等待条件里的整数常量（字面量、负号）；不是就返回 None。"""
        if isinstance(node, ast.Constant) and isinstance(node.value, int) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inner = Statements._wait_value(node.operand)
            return None if inner is None else (-inner if isinstance(node.op, ast.USub) else inner)
        return None

    def atomic_sem_scope(self, call):
        """原子操作的 sem / scope：合法取值见 Triton 文档；缺省按 acq_rel / gpu。"""
        def text(name, default):
            node = self.keyword(call, name)
            if node is None:
                return default
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
                raise TritonError(f"{_func_name(call.func)} 的 {name}= 必须是字符串常量")
            return node.value
        sem, scope = text("sem", "acq_rel"), text("scope", "gpu")
        if sem not in ("relaxed", "acquire", "release", "acq_rel"):
            raise TritonError(f"sem= 只能是 relaxed / acquire / release / acq_rel，遇到 {sem!r}")
        if scope not in ("cta", "gpu", "sys"):
            raise TritonError(f"scope= 只能是 cta / gpu / sys，遇到 {scope!r}")
        return sem, scope

    def atomic_ordering(self, call) -> bool:
        """原子操作带不带 release 语义（跨程序的顺序要 scope 为 gpu 或 sys）。"""
        sem, scope = self.atomic_sem_scope(call)
        return sem in ("release", "acq_rel") and scope in ("gpu", "sys")

    def _lock_of(self, call):
        """这次原子操作是不是作用在 locks: 声明的锁上；是就返回锁指针的名字。"""
        if not self.locks or not call.args or self.keyword(call, "mask"):
            return None
        ptr = self.base_pointer(call.args[0])
        return ptr if ptr in self.locks else None

    def _stmt_while(self, node):
        """自旋等待标志：while tl.load(指针 + 偏移) == 常量: pass，
        或带 acquire 语义的原子读 while tl.atomic_add(指针 + 偏移, 0, sem="acquire") == 常量: pass。"""
        if self.freeze_at_load:
            self.frozen = True   # 等待也是读内存：规约的前条件只能引用它之前定义的变量
            return
        if node.orelse or any(not isinstance(stmt, ast.Pass) for stmt in node.body):
            raise TritonError("while 循环目前只支持自旋等待：while tl.load(指针 + 偏移) == 常量: pass")
        test = node.test
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], (ast.Eq, ast.NotEq))):
            raise TritonError("自旋等待的条件只支持 tl.load(...) == 常量 和 tl.load(...) != 常量")
        call, const_node = test.left, test.comparators[0]
        const = Statements._wait_value(const_node)
        if const is None:
            raise TritonError("自旋等待比较的值必须是整数常量")
        fname = _func_name(call.func) if isinstance(call, ast.Call) else ""
        if fname == "tl.atomic_cas" and len(call.args) == 3 and self._lock_of(call) is not None:
            # 获取锁：比较值 0、新值 1，旧值不是 0 就重试
            if not isinstance(test.ops[0], ast.NotEq) or const != 0 \
                    or Statements._wait_value(call.args[1]) != 0 \
                    or Statements._wait_value(call.args[2]) != 1:
                raise TritonError("获取锁要写成 while tl.atomic_cas(锁, 0, 1, sem=\"acquire\") != 0: pass")
            sem, scope = self.atomic_sem_scope(call)
            if sem not in ("acquire", "acq_rel") or scope not in ("gpu", "sys"):
                raise TritonError("获取锁的原子操作要带 acquire 语义且跨程序：sem=\"acquire\"，scope 为 gpu 或 sys")
            if self.lock_depth:
                raise TritonError("临界区里不能再获取锁（暂只支持一把锁）")
            if self.loop_names or self.loop_vars:
                raise TritonError("锁不能写在 for 循环里")
            ptr, index, _shape, offset, peer = self.pointer_expr_peer(call.args[0])
            if peer is not None:
                raise TritonError("锁不能是别的 rank 的")
            if offset:
                raise TritonError("锁的地址不能带偏移：整个内核用同一把锁")
            self.lock_depth, self.lock_nested = 1, self.nested
            if self.inline:
                return
            # 逐 lane 过程里获取是立即成功的：本 lane 持锁（锁的值是 1），别的 lane 排队由互斥前提保证
            self.bounds_assert(ptr, index, None)
            self.emit(f"{self.mem(ptr)}[{index}] := 1;")
            self.lock_enter()
            return
        if self.lock_depth:
            raise TritonError("临界区里不能等待：持锁的 lane 必须能跑到释放，否则别的 lane 永远拿不到锁")
        ordering, wait_scope = False, "gpu"
        if fname == "tl.load" and len(call.args) == 1 and not call.keywords:
            pass
        elif fname in ("tl.atomic_add", "tl.atomic_cas") and not self.keyword(call, "mask"):
            # 原子读：加 0、或比较值等于新值的比较交换（都不改内存），要带 acquire 语义
            sem, scope = self.atomic_sem_scope(call)
            if sem not in ("acquire", "acq_rel") or scope not in ("gpu", "sys"):
                raise TritonError("自旋等待用的原子读要带 acquire 语义且跨程序："
                                  "sem=\"acquire\"（或 acq_rel），scope 为 gpu 或 sys")
            if fname == "tl.atomic_add":
                if len(call.args) != 2 or Statements._wait_value(call.args[1]) != 0:
                    raise TritonError("自旋等待用 tl.atomic_add(标志, 0, sem=\"acquire\")：第二个参数必须是 0")
            else:
                if len(call.args) != 3 or Statements._wait_value(call.args[1]) != const \
                        or Statements._wait_value(call.args[2]) != const:
                    raise TritonError("自旋等待用 tl.atomic_cas(标志, c, c, sem=\"acquire\")："
                                      "比较值和新值都必须是等待条件里的常量")
            ordering, wait_scope = True, scope
        else:
            raise TritonError("自旋等待的条件只支持 tl.load(指针 + 偏移)、"
                              "tl.atomic_add(指针 + 偏移, 0, sem=\"acquire\")、"
                              "tl.atomic_cas(指针 + 偏移, c, c, sem=\"acquire\") 与整数常量比较")
        if self.loop_names or self.loop_vars:
            raise TritonError("自旋等待不能写在 for 循环里")
        for text in self.branch_conds:
            if not self.uniform(text, lanes=True):
                raise TritonError("自旋等待所在分支的条件不能依赖读进来的值")
        ptr, index, _shape, offset, peer = self.pointer_expr_peer(call.args[0])
        if peer is not None:
            raise TritonError("自旋等待只能读本 rank 的标志：要等别的 rank 置的标志，读本 rank 的对称缓冲区")
        if self.dtypes.get(ptr) == "f32":
            raise TritonError(f"标志指针 {ptr} 不能是 f32")
        op = "==" if isinstance(test.ops[0], ast.Eq) else "!="
        wait = Wait(ptr, index, offset, op, const, self.src_line, tuple(self.path_conds),
                    len(self.accesses), ordering, wait_scope)
        self.waits.append(wait)
        self.flag_ptrs.add(ptr)
        if self.inline:
            return
        # 逐 lane 过程里不展开自旋：标志由别的 lane 置位，这里把它的值换成一个任意值并要求它
        # 满足退出条件（死锁检查保证这个 lane 确实等得到，见 side_conditions._deadlock）。
        # 不能直接 assume 原内存图上的值：那会与入口时的值矛盾，等待之后的代码全成空真。
        self.bounds_assert(ptr, index, None)
        fresh = self.fresh()
        self.declare(fresh)
        self.emit(f"{self.mem(ptr)}[{index}] := {fresh};")
        self.emit(f"assume {fresh}" + (f" != {const}" if op == "==" else f" == {const}") + ";")
        self.wait_positions[id(wait)] = self.base + len(self.stmts)   # 整段代码里的位置

    def _stmt_if(self, node, saved_depth=0):
        """if：逐 lane 过程里翻译成 if / else；内联重放时按 decisions 走其中一条路径。"""
        if self.inline:
            if self.freeze_at_load:
                # requires 只引用读内存之前定义的变量；分支里定义的变量在另一条路径上不存在
                if any(isinstance(n, (ast.Assign, ast.AugAssign))
                       for branch in (node.body, node.orelse)
                       for n in ast.walk(ast.Module(body=branch, type_ignores=[]))):
                    raise TritonError("requires 里不能引用定义在 if 分支里的变量")
                return
            if not self.decisions:
                raise TritonError("分支组合超过上限")
            decision = self.decisions.pop(0)
            self.check_poison = True
            try:
                cond = self.boolean(node.test)
            finally:
                self.check_poison = False
            self.path_conds.append(cond if decision else f"!({cond})")
            self.branch_conds.append(cond)
            self.nested += 1
            try:
                for stmt in (node.body if decision else node.orelse):
                    self.stmt(stmt)
            finally:
                self.nested -= 1
                self.branch_conds.pop()
            if self.lock_depth != saved_depth:
                raise TritonError("锁的获取和释放必须成对出现在同一块里")
            return
        cond = self.boolean(node.test)
        saved, mark = self.seg, len(self.path_stores)
        self.branch_conds.append(cond)
        self.src_line = node.lineno
        self.emit(f"if ({cond}) {{")
        try:
            then_stmts, then_trace = self.block_stmts(node.body, close=saved)
            self.stmts += then_stmts
            self.src_line = node.lineno
            self.emit("} else {")
            else_stmts, else_trace = self.block_stmts(node.orelse, close=saved)
            self.stmts += else_stmts
        finally:
            self.branch_conds.pop()
        self.seg = saved
        del self.path_stores[mark:]   # 分支里的写入不在之后的路径上
        self.trace.append(("if", cond, then_trace, else_trace))
        self.src_line = node.lineno
        self.emit("}")

    def _stmt_call(self, call):
        fname = _func_name(call.func)
        if fname == "tl.store":
            self.store(call)
            return
        if fname in ATOMIC_CALLS:
            if self._lock_of(call) is not None:
                # 释放锁
                if fname != "tl.atomic_xchg" or len(call.args) != 2 \
                        or Statements._wait_value(call.args[1]) != 0:
                    raise TritonError("释放锁要写成 tl.atomic_xchg(锁, 0, sem=\"release\")")
                sem, scope = self.atomic_sem_scope(call)
                if sem not in ("release", "acq_rel") or scope not in ("gpu", "sys"):
                    raise TritonError("释放锁的原子操作要带 release 语义且跨程序：sem=\"release\"，scope 为 gpu 或 sys")
                if self.lock_depth != 1 or self.nested != self.lock_nested:
                    raise TritonError("锁的获取和释放必须成对出现在同一块里（先获取后释放，中间不能隔着一个分支）")
                self.lock_depth = 0
                self.lock_leave()
            self.eval_call(call)   # 返回值丢弃
            return
        if fname == "tl.debug_barrier":
            self.barrier(call)
            return
        raise TritonError(f"不支持的语句调用 {fname}")
