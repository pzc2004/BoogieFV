"""Translator 的函数调用部分：tl.* 算子、规约里的 read / sum / atomic_sum、归约循环。"""

import ast
from .model import MATH_FUNCS
from .model import Access
from .model import SUM_NAMES
from .model import TritonError
from .syntax import _as_sum
from .syntax import _broadcast
from .syntax import _func_name
from .syntax import _substitute
from .syntax import _unit_step


class Builtins:
    """函数调用的翻译：每个内建函数一个方法，eval_call 负责按名字分派。
    """

    def keyword(self, call, name):
        for kw in call.keywords:
            if kw.arg == name:
                return kw.value
        return None

    def base_pointer(self, node):
        """p + off1 + off2 ... 形式的指针表达式里的指针参数名；不是这种形式时返回 None。"""
        terms = []

        def collect(n):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                collect(n.left)
                collect(n.right)
            else:
                terms.append(n)

        collect(node)
        bases = [t.id for t in terms if isinstance(t, ast.Name) and t.id in self.pointers]
        return bases[0] if len(bases) == 1 else None

    def peer_mem(self, ptr, peer):
        """访问别的 rank 的内存时用的内存图名（本地访问就是 mem / memf）。"""
        if peer is None:
            return self.mem(ptr)
        return f"__peerf{peer}" if self.dtypes.get(ptr) == "f32" else f"__peer{peer}"

    def peer_old(self, ptr, peer):
        """别的 rank 的内存在入口时的图名（__peer{j}__old）。"""
        return f"{self.peer_mem(ptr, peer)}__old"

    def symm_base(self, call):
        """triton_dist.symm_at(p, j)：返回 (指针参数名, rank j)；j 必须是编译期常量。"""
        if len(call.args) != 2 or call.keywords:
            raise TritonError("symm_at 需要 (指针参数, rank) 两个参数")
        if not (isinstance(call.args[0], ast.Name) and call.args[0].id in self.pointers):
            raise TritonError("symm_at 的第一个参数必须是指针参数")
        ptr = call.args[0].id
        if self.peers is None:
            raise TritonError("symm_at 只能用在文件开头的 docstring 里写了 symmetric: 的文件里")
        if ptr not in self.symmetric:
            raise TritonError(f"{ptr} 不是对称缓冲区：要在文件开头的 docstring 里用 symmetric: 声明")
        from .replay import _eval_int      # 借用反例重放的求值器：rank 表达式必须是编译期常量
        # 逐 lane 翻译时 rank 是局部变量，按不变式的规则展开成定义式再求值
        peer = _eval_int(self.inv_arith(call.args[1]), {})
        if peer is None or not (0 <= peer < self.peers):
            raise TritonError("symm_at 的 rank 必须是 0 到 rank 数之间的整数常量"
                              "（rank() / num_ranks() 的整数运算）")
        return ptr, peer

    def pointer_expr(self, node):
        """把 p + off1 + off2 ... 形式的指针表达式拆成 (指针参数, 绝对地址文本, 形状, 偏移)。"""
        return self.pointer_expr_peer(node)[:4]

    def pointer_expr_peer(self, node):
        """同 pointer_expr，另外返回访问的是哪个 rank 的内存：本地是 None，
        triton_dist.symm_at(p, j) + off1 + … 是 rank j（编译期常量）。"""
        node = _as_sum(node)
        terms = []

        def collect(n):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                collect(n.left)
                collect(n.right)
            else:
                terms.append(n)

        collect(node)
        def is_symm(t):
            return isinstance(t, ast.Call) and _func_name(t.func) == "triton_dist.symm_at"

        bases = [t for t in terms if (isinstance(t, ast.Name) and t.id in self.pointers) or is_symm(t)]
        if len(bases) != 1:
            raise TritonError(f"指针表达式必须写成 <指针参数> + <偏移>（可多项相加），遇到 {ast.dump(node)}")
        peer = None
        if is_symm(bases[0]):
            ptr, peer = self.symm_base(bases[0])
            if peer == self.rank:
                raise TritonError("symm_at 指向本 rank 自己：直接用本地指针")
        else:
            ptr = bases[0].id
        shape = ()
        parts = []
        for term in terms:
            if term is bases[0]:
                continue
            if self.is_float(term):
                raise TritonError(f"地址偏移必须是整数：{ast.dump(term)} 是浮点值")
            if not self.relaxed:
                self.check_poison = True
            try:
                text, term_shape = self.eval_arith(term)
            finally:
                self.check_poison = False
            parts.append(text)
            shape = _broadcast(shape, term_shape)
        offset = " + ".join(parts)
        # 偏移可以为空：tl.load(p) / tl.atomic_add(p, x) 这样直接写指针参数（所有 lane 同一个地址）
        return ptr, (f"({ptr} + {offset})" if parts else ptr), shape, offset, peer

    def eval_mask(self, mask_node, index_shape):
        """掩码：形状要与地址一致；内联重放时不允许依赖循环变量或循环里赋值的变量。"""
        if mask_node is None:
            return None, ()
        self.check_poison = True
        try:
            mask, mask_shape = self.eval_bool(mask_node)
        finally:
            self.check_poison = False
        _broadcast(mask_shape, index_shape)
        return mask, mask_shape

    def bounds_assert(self, ptr, index, mask):
        size = self.sizes.get(ptr)
        if size is None:
            return
        cond = f"(0 <= {index} - {ptr} && {index} - {ptr} < {size})"
        text = cond if mask is None else f"({mask}) ==> {cond}"
        self.trace.append(("assert", ptr, text, self.src_line))
        self.emit(f"assert {text};")

    def frame(self, a):
        """frame 条件：被掩码屏蔽的地址（落在声明的缓冲区范围内的）没有被改过。

        范围之外被屏蔽的地址不归这个指针管：别的指针可以在那里写（指针之间只按声明的范围
        disjoint），所以只管范围内的地址。
        """
        if a.ptr in self.lock_protected:
            # 受保护的数据由持锁者决定：别的 lane 可能在临界区里改过它，"没被改过"不适用
            return "true"
        cond = f"!({a.mask})"
        size = self.sizes.get(a.ptr)
        if size is not None:
            cond += f" && (0 <= {a.index} - {a.ptr} && {a.index} - {a.ptr} < {size})"
        return f"{cond} ==> {self.unchanged(a)}"

    # 函数名 -> 处理方法。新增内建函数时在这里登记一条。
    CALLS = {
        "tl.arange": "_call_arange",
        "tl.program_id": "_call_program_id",
        "triton_dist.rank": "_call_rank",
        "triton_dist.num_ranks": "_call_num_ranks",
        "tl.load": "_call_load",
        "tl.where": "_call_where",
        "tl.atomic_add": "_call_atomic_add",
        "tl.atomic_max": "_call_atomic_max",
        "tl.atomic_min": "_call_atomic_min",
        "tl.atomic_xchg": "_call_atomic_xchg",
        "tl.atomic_cas": "_call_atomic_cas",
        "tl.cumsum": "_call_cumsum",
        "tl.sort": "_call_sort",
        "tl.flip": "_call_flip",
        "tl.max": "_call_reduce",
        "tl.min": "_call_reduce",
        "tl.sum": "_call_reduce",
        "tl.full": "_call_full",
        "tl.zeros": "_call_zeros",
        "tl.zeros_like": "_call_zeros_like",
        "tl.maximum": "_call_minmax",
        "tl.minimum": "_call_minmax",
        "tl.abs": "_call_abs",
        "tl.trans": "_call_trans",
        "tl.reshape": "_call_reshape",
        "tl.view": "_call_reshape",
        "tl.dot": "_call_dot",
        "read": "_call_read",
        "old_read": "_call_read",
        "sum": "_call_sum",
        "atomic_sum": "_call_atomic_sum",
    }

    # f32 -> f32 的数学函数：按未解释函数建模（没有公理），只验证内存安全、竞争与覆盖性
    for _name in MATH_FUNCS:
        CALLS[f"tl.{_name}"] = "_call_math"
        CALLS[f"tl.math.{_name}"] = "_call_math"

    def eval_call(self, node):
        """函数调用：按名字分派到下面的处理方法，返回 (文本, 形状)。"""
        fname = _func_name(node.func)
        handler = self.CALLS.get(fname)
        if handler is None:
            raise TritonError(f"不支持的函数调用 {fname}")
        return getattr(self, handler)(node)

    def _call_arange(self, node):
        # 裸的 tl.arange 是一维 tile，按第 0 维取值；二维内核里只能单独用于一维的地址、掩码或值。
        # (k + tl.arange(0, BK))[None, :] 这样的补维表达式里，按补出来的那一维取值。
        length = self._arange_length(node)
        return self._lane(self.arange_axis, length), (length,)

    def _call_rank(self, node):
        """triton_dist.rank()：本实例是哪个 rank（编译期常量）。"""
        if self.rank is None:
            raise TritonError("triton_dist.rank() 只能用在文件开头的 docstring 里写了 symmetric: 的文件里")
        return str(self.rank), ()

    def _call_num_ranks(self, node):
        """triton_dist.num_ranks()：一共有几个 rank（编译期常量）。"""
        if self.peers is None:
            raise TritonError("triton_dist.num_ranks() 只能用在文件开头的 docstring 里写了 symmetric: 的文件里")
        return str(self.peers), ()

    def _call_program_id(self, node):
        axis = node.args[0] if node.args else self.keyword(node, "axis")
        if not (isinstance(axis, ast.Constant) and isinstance(axis.value, int)
                and not isinstance(axis.value, bool)):
            raise TritonError("tl.program_id 的 axis 必须是整数常量")
        if axis.value not in (0, 1):
            raise TritonError("只支持 tl.program_id(axis=0) 和 axis=1")
        name = f"__pid{axis.value}"
        self.grid.setdefault(name, f"n_programs{axis.value}")
        return name, ()

    def _call_read(self, node):
        """规约里的 read(p, off) / old_read(p, off)：读 p + off 处的元素。"""
        fname = _func_name(node.func)
        if len(node.args) != 2:
            raise TritonError(f"{fname} 需要 (指针, 偏移) 两个参数")
        ptr = node.args[0]
        peer = None
        if isinstance(ptr, ast.Call) and _func_name(ptr.func) == "triton_dist.symm_at":
            # 读别的 rank 的对称缓冲区：read(triton_dist.symm_at(p, j), off)；j 是本 rank 时就是本地
            ptr, peer = self.symm_base(ptr)
            if peer == self.rank:
                peer = None
        elif not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
            raise TritonError(f"{fname} 的第一个参数必须是指针参数")
        if isinstance(ptr, ast.Name):
            ptr = ptr.id
        offset = self._inv_offsets.get(id(node)) if self.inv_mode else None
        index = f"({ptr} + {offset if offset is not None else self.arith(node.args[1])})"
        if peer is not None:
            mem = self.peer_mem(ptr, peer) if fname == "read" else self.peer_old(ptr, peer)
            return f"{mem}[{index}]", ()
        mem = self.mem(ptr) if fname == "read" else self.entry_mem(ptr)
        if fname == "read" and ptr in self.view_ptrs and self.inv_views:
            mem = f"{mem}_r"   # 只读视图：等于这一段开始时的内存，见 frontend._build_lane
        if fname == "read" and self.inv_mode and self._inv_peers.get(id(node)) is not None:
            mem = self.peer_mem(ptr, self._inv_peers[id(node)])   # release: 说的是写到别的 rank 的数据
        if fname == "read" and self.inv_mode and id(node) in self._inv_entry:
            mem = self.entry_mem(ptr)   # 读的是本 lane 没写过的指针：值就是入口时的值
        return f"{mem}[{index}]", ()

    def _call_load(self, node):
        if not node.args:
            raise TritonError("tl.load 缺少指针参数")
        ty = "f32" if self.is_float(node) else "int"
        if self.freeze_at_load:
            self.frozen = True
            return self.zero(ty), ()
        if self.inline_view:
            _ptr, _index, index_shape, _offset, _peer = self.pointer_expr_peer(node.args[0])
            return self.zero(ty), index_shape
        if self.inline and self.loop_names:
            # 循环里的读取：地址和掩码不随迭代变化时，按普通的读取进旁条件（与别的 lane 的
            # 写入比地址）；地址随迭代变化的不进旁条件，只记下读了哪个指针
            try:
                ptr, index, index_shape, offset, peer = self.pointer_expr_peer(node.args[0])
                mask, _mask_shape = self.eval_mask(self.keyword(node, "mask"), index_shape)
            except TritonError:
                self.check_poison, self.relaxed = False, True
                try:
                    ptr, _index, index_shape, _offset, peer = self.pointer_expr_peer(node.args[0])
                finally:
                    self.relaxed = False
                self.loop_loads.add(ptr)
                return self.zero(ty), index_shape
        else:
            ptr, index, index_shape, offset, peer = self.pointer_expr_peer(node.args[0])
            mask, _mask_shape = self.eval_mask(self.keyword(node, "mask"), index_shape)
        other_node = self.keyword(node, "other")
        if other_node is not None:
            other, other_shape = self.eval_arith(other_node)
            if ty == "f32" and not self.is_float(other_node):
                other = self.promote(other_node)
            elif ty == "int" and self.is_float(other_node):
                raise TritonError(f"tl.load 的 other= 不能把浮点值读进 int 指针 {ptr}")
        else:
            other, other_shape = self.zero(ty), ()
        shape = _broadcast(index_shape, other_shape)
        if ptr in self.locks:
            raise TritonError(f"锁指针 {ptr} 不能直接读：它在临界区里由持锁的 lane 保护")
        acc = Access("load", ptr, index, mask, self.src_line, tuple(self.path_conds), offset, seg=self.seg)
        acc.cs = self.lock_depth > 0
        acc.peer = peer
        self.accesses.append(acc)
        if self.inline:
            # 内联重放里读到的值就是 mem[地址]；写过之后再读的值算不出来
            return (self.zero(ty) if self.inline_stores else f"{self.peer_mem(ptr, peer)}[{index}]"), shape
        self.bounds_assert(ptr, index, mask)
        tmp = self.fresh()
        self.emit(f"var {tmp}: {ty};")
        read = f"{self.peer_mem(ptr, peer)}[{index}]"
        if mask is None:
            self.emit(f"{tmp} := {read};")
            self.trace.append(("assign", tmp, read, ty))
        else:
            self.emit(f"if ({mask}) {{ {tmp} := {read}; }} else {{ {tmp} := {other}; }}")
            self.trace.append(("if", mask, [("assign", tmp, read, ty)],
                               [("assign", tmp, other, ty)]))
        return tmp, shape

    def _call_where(self, node):
        if self.freeze_at_load:
            self.frozen = True
            return "0", ()
        if len(node.args) != 3:
            raise TritonError("tl.where 需要 (条件, 真值, 假值)")
        cond, cond_shape = self.eval_bool(node.args[0])
        left, left_shape = self.eval_arith(node.args[1])
        right, right_shape = self.eval_arith(node.args[2])
        if self.is_float(node.args[1]) or self.is_float(node.args[2]):
            ty = "f32"
            if not self.is_float(node.args[1]):
                left = self.promote(node.args[1])
            if not self.is_float(node.args[2]):
                right = self.promote(node.args[2])
        else:
            ty = "int"
        shape = _broadcast(_broadcast(left_shape, right_shape), cond_shape)
        if self.inline or self.inline_view:
            return self.zero(ty), shape
        tmp = self.fresh()
        self.emit(f"var {tmp}: {ty};")
        self.emit(f"if ({cond}) {{ {tmp} := {left}; }} else {{ {tmp} := {right}; }}")
        self.trace.append(("if", cond, [("assign", tmp, left, ty)],
                           [("assign", tmp, right, ty)]))
        return tmp, shape

    def _call_atomic_add(self, node):
        return self._call_atomic(node, "add")

    def _call_atomic_max(self, node):
        return self._call_atomic(node, "max")

    def _call_atomic_min(self, node):
        return self._call_atomic(node, "min")

    def _call_atomic_xchg(self, node):
        return self._call_atomic(node, "xchg")

    def _call_atomic_cas(self, node):
        return self._call_atomic(node, "cas")

    def _call_atomic(self, node, op):
        fname = _func_name(node.func)
        if len(node.args) < (3 if op == "cas" else 2):
            raise TritonError(f"{fname} 需要 (指针, 比较值, 新值)" if op == "cas"
                              else f"{fname} 需要 (指针, 值)")
        ptr, index, index_shape, offset, peer = self.pointer_expr_peer(node.args[0])
        value, value_shape = self.eval_arith(node.args[1])
        ty = "f32" if self.dtypes.get(ptr) == "f32" else "int"
        if op != "add" and ty == "f32":
            raise TritonError(f"{fname} 暂只支持 int 指针")
        if ty == "f32" and not self.is_float(node.args[1]):
            value = self.promote(node.args[1])
        elif ty == "int" and self.is_float(node.args[1]):
            raise TritonError(f"{fname} 不能把浮点值写到 int 指针 {ptr} 上")
        shape = _broadcast(value_shape, index_shape)
        compare = None
        if op == "cas":
            compare, compare_shape = self.eval_arith(node.args[2])
            shape = _broadcast(compare_shape, shape)
        mask, _mask_shape = self.eval_mask(self.keyword(node, "mask"), index_shape)
        acc = Access("atomic", ptr, index, mask, self.src_line,
                     tuple(self.path_conds), offset, None, value, self.seg, op)
        acc.ordering = self.atomic_ordering(node)
        acc.scope = self.atomic_sem_scope(node)[1]
        acc.peer = peer
        acc.in_loop = bool(self.loop_names or self.loop_vars)
        # 与普通写入一样记下它依赖哪些网格变量：地址、值、掩码都与 lane 无关时，同一个程序的各个 lane
        # 做的是同一个原子操作（交换同一个值、比较交换同一对值），按良性冗余处理
        support = self.expr_support(value, node.args[1]) | self.access_support(acc)
        if op == "cas":
            support |= self.expr_support(compare, node.args[2])
        acc.support = frozenset(support)
        acc.cs = self.lock_depth > 0
        self.store_paths[id(acc)] = list(self.path_stores)
        if not self.inline and not self.inline_view:
            self.store_states[id(acc)] = (dict(self.inv_defs), set(self.inv_bad), set(self.locals),
                                          set(self.loop_vars))
            self.store_positions[id(acc)] = self.base + len(self.stmts)
        self.accesses.append(acc)
        if self.inline or self.inline_view:
            self.inline_stores += 1
            return self.zero(ty), shape
        self.bounds_assert(ptr, index, mask)
        tmp = self.fresh()
        self.emit(f"var {tmp}: {ty};")
        mem = self.peer_mem(ptr, peer)
        # 原子操作返回的旧值取决于各 lane 的原子操作以什么顺序串行化：验证时按无约束变量处理
        # （规约和循环不变式必须对所有可能的旧值成立）；重放时由调度器换成当时内存里的值。
        self.atomic_reads.append((tmp, mem, index))
        read = f"{mem}[{index}]"
        if op == "add":
            write = f"{mem}[{index}] := {tmp} + {value};"
        elif op == "max":
            write = f"{mem}[{index}] := ite({tmp} > {value}, {tmp}, {value});"
        elif op == "min":
            write = f"{mem}[{index}] := ite({tmp} < {value}, {tmp}, {value});"
        elif op == "xchg":
            write = f"{mem}[{index}] := {value};"
        else:   # cas：旧值等于比较值时换成新值
            write = f"{mem}[{index}] := ite({tmp} == {compare}, {value}, {tmp});"
        if mask is None:
            self.emit(f"havoc {tmp};")
            self.emit(write)
            self.trace.append(("assign", tmp, read, ty))
        else:
            zero = self.zero(ty)
            self.emit(f"if ({mask}) {{ havoc {tmp}; {write} }} else {{ {tmp} := {zero}; }}")
            self.trace.append(("if", mask, [("assign", tmp, read, ty)],
                               [("assign", tmp, zero, ty)]))
        # 读和写要么是相邻的两条语句，要么在同一条 if 语句里
        self.atomic_stmts.update(range(len(self.stmts) - (2 if mask is None else 1),
                                        len(self.stmts)))
        self.tainted.add(tmp)
        return tmp, shape

    def _call_reduce(self, node):
        return self.eval_reduce(node, _func_name(node.func))

    def _call_sum(self, node):
        """规约里的 sum(p, a, b)：p[a] + … + p[b-1]，用未解释函数 __sumi 表示。"""
        if self.inv_mode:
            raise TritonError("barrier: 里暂不支持 sum(...)（请改写成 read / old_read）")
        if len(node.args) != 3:
            raise TritonError("sum 需要 (指针, 下界, 上界) 三个参数")
        ptr = node.args[0]
        if not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
            raise TritonError("sum 的第一个参数必须是指针参数")
        if self.is_float(node.args[1]) or self.is_float(node.args[2]):
            raise TritonError("sum 的下界和上界必须是整数")
        # 下界、上界是相对指针的偏移，与 read(p, off) 一致
        lo = f"({ptr.id} + {self.arith(node.args[1])})"
        hi = f"({ptr.id} + {self.arith(node.args[2])})"
        mem = self.mem(ptr.id)
        if ptr.id in self.view_ptrs:
            mem = f"{mem}_r"   # 只读视图：等于写之前的内存
        ty = "f32" if self.dtypes.get(ptr.id) == "f32" else "int"
        self.used_sums.add(ty)
        self.sum_ptrs.add(ptr.id)
        return f"{SUM_NAMES[ty][0]}({mem}, {lo}, {hi})", ()

    def _call_atomic_sum(self, node):
        """规约里的 atomic_sum(p, i)：命中 p + i 的原子加的贡献之和（见 atomic.py）。"""
        if len(node.args) != 2:
            raise TritonError("atomic_sum 需要 (指针, 地址) 两个参数")
        ptr = node.args[0]
        if not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
            raise TritonError("atomic_sum 的第一个参数必须是指针参数")
        if ptr.id not in self.atomic_ptrs:
            raise TritonError(f"atomic_sum 只能用在被 tl.atomic_add 写入的指针上：{ptr.id} 没有被原子加写入")
        if self.is_float(node.args[1]):
            raise TritonError("atomic_sum 的地址必须是整数")
        return f"__asum(({ptr.id} + {self.arith(node.args[1])}), {self.atomic_total})", ()

    def _call_full(self, node):
        if len(node.args) != 3:
            raise TritonError("tl.full 需要 (形状, 值, dtype)")
        shape_node, value_node = node.args[0], node.args[1]
        if not isinstance(shape_node, (ast.Tuple, ast.List)) or not shape_node.elts:
            raise TritonError("tl.full 的形状要写成 (BLOCK,) 或 (BLOCK_M, BLOCK_N)")
        shape = tuple(self.arith(e) for e in shape_node.elts)
        if len(shape) != (2 if self.two_d else 1):
            raise TritonError("tl.full 的形状维数与内核不一致")
        text, _ = self.eval_arith(value_node)
        return text, shape

    def _call_math(self, node):
        """tl.exp / tl.log / tl.sqrt …：f32 -> f32，结果是未解释函数 __f_<名字> 的应用。"""
        fname = _func_name(node.func)
        name = fname.split(".")[-1]
        if len(node.args) != 1:
            raise TritonError(f"{fname} 需要一个参数")
        arg = node.args[0]
        text, shape = self.eval_arith(arg)
        if not self.is_float(arg):
            text = self.promote(arg)   # int 字面量提升；int 变量不行
        self.used_math.add(name)
        return f"__f_{name}({text})", shape

    def _call_abs(self, node):
        """tl.abs：int 取相反数（负数取反）；f32 按符号位取反（-0.0 也取反，NaN 原样返回）。"""
        if len(node.args) != 1:
            raise TritonError("tl.abs 需要一个参数")
        arg = node.args[0]
        text, shape = self.eval_arith(arg)
        ty = "f32" if self.is_float(arg) else "int"
        if self.inline or self.inline_view:
            return self.zero(ty), shape
        tmp = self.fresh()
        self.emit(f"var {tmp}: {ty};")
        if ty == "f32":
            neg = f"(0.0 - {text})"
            self.check_finite(neg)
            cond = f"(({text} < 0.0) || samebits({text}, -0.0))"
            self.emit(f"if {cond} {{ {tmp} := {neg}; }} else {{ {tmp} := {text}; }}")
            self.trace.append(("if", cond, [("assign", tmp, neg, ty)],
                               [("assign", tmp, text, ty)]))
        else:
            neg = f"(-{text})"
            self.check_range(neg)
            cond = f"({text} < 0)"
            self.emit(f"if {cond} {{ {tmp} := {neg}; }} else {{ {tmp} := {text}; }}")
            self.trace.append(("if", cond, [("assign", tmp, neg, ty)],
                               [("assign", tmp, text, ty)]))
        return tmp, shape

    def _dtype_of(self, node) -> str:
        """tl.zeros 的 dtype 参数：tl.float32 -> f32，tl.int32 / tl.int64 -> int。"""
        if isinstance(node, ast.Attribute):
            name = _func_name(node)
        elif isinstance(node, ast.Call):
            name = _func_name(node.func)
        else:
            raise TritonError(f"dtype 要写成 tl.float32 或 tl.int32，遇到 {ast.dump(node)}")
        if name in ("tl.float32", "tl.float64"):
            return "f32"
        if name in ("tl.int8", "tl.int16", "tl.int32", "tl.int64", "tl.uint8", "tl.uint16",
                    "tl.uint32", "tl.uint64"):
            return "int"
        raise TritonError(f"dtype 只支持 tl.float32 和 tl.int32 / tl.int64，遇到 {name}")

    def _call_zeros(self, node):
        """tl.zeros((M, N), tl.float32)：每个元素都是 0 的 tile。"""
        if len(node.args) != 2:
            raise TritonError("tl.zeros 需要 (形状, dtype)")
        shape_node = node.args[0]
        if not isinstance(shape_node, (ast.Tuple, ast.List)) or not shape_node.elts:
            raise TritonError("tl.zeros 的形状要写成 (BLOCK,) 或 (BLOCK_M, BLOCK_N)")
        shape = tuple(self.arith(e) for e in shape_node.elts)
        if len(shape) != (2 if self.two_d else 1):
            raise TritonError("tl.zeros 的形状维数与内核不一致")
        return self.zero(self._dtype_of(node.args[1])), shape

    def _call_zeros_like(self, node):
        """tl.zeros_like(x)：与 x 同形状的全 0 tile。"""
        if len(node.args) != 1:
            raise TritonError("tl.zeros_like 需要一个参数")
        text, shape = self.eval_arith(node.args[0])
        return self.zero("f32" if self.is_float(node.args[0]) else "int"), shape

    def _call_dot(self, node):
        """tl.dot(a, b, acc=None)：a [M, K] 与 b [K, N] 的矩阵乘，结果 [M, N]。

        结果按未解释函数建模（每个调用点一个）：张量核的累加顺序与舍入由硬件决定，模型不断言
        数值，只验证内存安全、竞争与覆盖性。
        """
        if len(node.args) not in (2, 3):
            raise TritonError("tl.dot 需要 (a, b) 或 (a, b, acc)")
        # TF32：Triton 的 tl.dot 默认 allow_tf32=True（张量核按 10 位尾数相乘）。关掉它
        # （allow_tf32=False，或新版的 input_precision="ieee"）才与 float32 参考逐元素一致。
        tf32 = True
        allow = self.keyword(node, "allow_tf32")
        if allow is not None:
            if not (isinstance(allow, ast.Constant) and isinstance(allow.value, bool)):
                raise TritonError("tl.dot 的 allow_tf32 只能写 True 或 False")
            tf32 = allow.value
        precision = self.keyword(node, "input_precision")
        if precision is not None:
            if not (isinstance(precision, ast.Constant) and isinstance(precision.value, str)
                    and precision.value in ("ieee", "tf32", "tf32x3")):
                raise TritonError('tl.dot 的 input_precision 只能写 "ieee"、"tf32" 或 "tf32x3"')
            tf32 = precision.value != "ieee"
        if tf32:
            self.dot_tf32 = True
        _a, a_shape = self.eval_arith(node.args[0])
        _b, b_shape = self.eval_arith(node.args[1])
        if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[1] != b_shape[0]:
            raise TritonError(f"tl.dot 的两个参数必须是二维 tile，且 a 的列数等于 b 的行数："
                              f"{a_shape} 与 {b_shape}")
        ty = "f32" if (self.is_float(node.args[0]) or self.is_float(node.args[1])) else "int"
        shape = (a_shape[0], b_shape[1])
        acc = None
        if len(node.args) == 3:
            acc, acc_shape = self.eval_arith(node.args[2])
            if acc_shape != shape:
                raise TritonError(f"tl.dot 的 acc 形状与结果不一致：{acc_shape} 与 {shape}")
            if ty == "f32" and not self.is_float(node.args[2]):
                acc = self.promote(node.args[2])
            elif ty == "int" and self.is_float(node.args[2]):
                raise TritonError("tl.dot 的结果是整数，acc 不能是浮点值")
        self.last_support = set(self.grid)   # 结果依赖所有 lane
        if self.inline or self.inline_view:
            return self.zero(ty), shape
        self.dot_count += 1
        fn = f"__dot{self.dot_count}"
        self.used_dots[fn] = ty
        value = f"{fn}(__lane0, __lane1)" if acc is None else f"({acc} + {fn}(__lane0, __lane1))"
        tmp = self.fresh()
        self.emit(f"var {tmp}: {ty};")
        self.emit(f"{tmp} := {value};")
        self.trace.append(("assign", tmp, value, ty))
        return tmp, shape

    def _call_tile_fn(self, node, fname):
        """tl.cumsum / tl.sort / tl.flip：整块 tile 上的操作，结果按未解释函数建模（每个调用点一个）。

        模型不断言数值，只验证内存安全、竞争与覆盖性。
        """
        if len(node.args) != 1:
            raise TritonError(f"{fname} 需要一个 tile 参数")
        _x, shape = self.eval_arith(node.args[0])
        if len(shape) not in (1, 2):
            raise TritonError(f"{fname} 的参数必须是一维或二维 tile")
        ty = "f32" if self.is_float(node.args[0]) else "int"
        self.last_support = set(self.grid)   # 结果依赖所有 lane
        if self.inline or self.inline_view:
            return self.zero(ty), shape
        self.tile_fn_count += 1
        fn = f"__{fname.split('.')[-1]}{self.tile_fn_count}"
        self.used_tile_fns[fn] = (ty, len(shape))
        lanes = ", ".join(f"__lane{axis}" for axis in range(len(shape)))
        value = f"{fn}({lanes})"
        tmp = self.fresh()
        self.emit(f"var {tmp}: {ty};")
        self.emit(f"{tmp} := {value};")
        self.trace.append(("assign", tmp, value, ty))
        return tmp, shape

    def _call_cumsum(self, node):
        return self._call_tile_fn(node, "tl.cumsum")

    def _call_sort(self, node):
        return self._call_tile_fn(node, "tl.sort")

    def _call_flip(self, node):
        return self._call_tile_fn(node, "tl.flip")

    def _reindexed(self, name, mapping, fname):
        """变量 name 直接来自不带掩码的 tl.load 时，把它的地址表达式按 mapping 重新取下标，
        返回 (指针, 新地址, 类型, 新形状)。mapping 里的替换同时进行。"""
        if name not in self.loads:
            raise TritonError(f"{fname} 的参数必须直接是 tl.load 的结果（先赋给变量）")
        ptr, arg_node, mask_node, shape = self.loads[name]
        if mask_node is not None:
            raise TritonError(f"{fname} 的参数 {name} 带掩码：掩码外的元素重新读不出来")
        if self.load_segs.get(name) != self.seg:
            raise TritonError(f"{fname} 的参数 {name} 与 {fname} 不在同一个 barrier 段里")
        if any(a.kind in ("store", "atomic") and a.ptr == ptr for a in self.accesses):
            raise TritonError(f"{fname} 的参数来自对 {ptr} 的读取，之后 {ptr} 又被写入，"
                              f"无法重新读出原来的元素")
        self.inline_view = True
        try:
            _ptr, index, _index_shape, _offset, _peer = self.pointer_expr_peer(arg_node)
            if _peer is not None:
                raise TritonError(f"{fname} 的输入不能是别的 rank 的内存")
        finally:
            self.inline_view = False
        fresh = {old: f"__reindex{k}" for k, old in enumerate(mapping)}
        for old, new in fresh.items():
            index = _substitute(index, {old: new})
        for old, new in fresh.items():
            index = _substitute(index, {new: mapping[old]})
        return ptr, index, ("f32" if self.dtypes.get(ptr) == "f32" else "int")

    def _emit_reindexed(self, ptr, index, ty, shape):
        """重新取下标读到的值：同程序的别的 lane 在本段开始时读到的那个元素（它与别的 lane 的
        写入不冲突，由那次读取自己的读写独立旁条件保证），所以读本段开始时的快照。"""
        if self.freeze_at_load:
            self.frozen = True
            return self.zero(ty), ()
        if self.inline or self.inline_view:
            return self.zero(ty), shape
        tmp = self.fresh()
        read = f"{self.old_mem(ptr)}[{index}]"
        self.emit(f"var {tmp}: {ty};")
        self.emit(f"{tmp} := {read};")
        self.trace.append(("assign", tmp, read, ty))
        return tmp, shape

    def _call_trans(self, node):
        """tl.trans(x)：二维 tile 转置，第 (i, j) 个元素是 x 的第 (j, i) 个元素。"""
        if len(node.args) != 1 or not isinstance(node.args[0], ast.Name):
            raise TritonError("tl.trans 的参数必须直接是 tl.load 的结果（先赋给变量）")
        name = node.args[0].id
        if name not in self.loads:
            raise TritonError("tl.trans 的参数必须直接是 tl.load 的结果（先赋给变量）")
        shape = self.loads[name][3]
        if len(shape) != 2:
            raise TritonError("tl.trans 只支持二维 tile")
        ptr, index, ty = self._reindexed(name, {"__lane0": "__lane1", "__lane1": "__lane0"},
                                          "tl.trans")
        return self._emit_reindexed(ptr, index, ty, (shape[1], shape[0]))

    def _call_reshape(self, node):
        """tl.reshape(x, (M, N)) / tl.view(x, (M, N))：形状不变时原样返回。

        改变形状暂不支持：本前端每个轴只有一个长度，reshape 之后 tile 的某一维要有新的长度，
        和别的 tile 冲突；请直接用二维下标取元素。
        """
        fname = _func_name(node.func)
        if len(node.args) != 2:
            raise TritonError(f"{fname} 需要 (tile, 新形状)")
        shape_node = node.args[1]
        if not isinstance(shape_node, (ast.Tuple, ast.List)) or not shape_node.elts:
            raise TritonError(f"{fname} 的新形状要写成 (M, N)")
        new_dims = []
        for e in shape_node.elts:
            value = e.value if isinstance(e, ast.Constant) else \
                self.consts.get(e.id) if isinstance(e, ast.Name) else None
            if not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
                raise TritonError(f"{fname} 的新形状各维必须是正整数常量"
                                  f"（字面量或 tl.constexpr 参数）")
            new_dims.append(str(value))
        if tuple(new_dims) != self.eval_arith(node.args[0])[1]:
            raise TritonError(f"{fname} 改变形状暂不支持：本前端每个轴只有一个长度，"
                              f"新形状 {tuple(new_dims)} 与 tile 的形状不一致；请直接用下标取元素")
        return self.eval_arith(node.args[0])

    def _call_minmax(self, node):
        """tl.maximum / tl.minimum。f32 按 maxNum / minNum：只有一个操作数是 NaN 时返回另一个。"""
        fname = _func_name(node.func)
        if len(node.args) != 2:
            raise TritonError(f"{fname} 需要两个参数")
        left, left_shape = self.eval_arith(node.args[0])
        right, right_shape = self.eval_arith(node.args[1])
        if self.is_float(node.args[0]) or self.is_float(node.args[1]):
            ty = "f32"
            if not self.is_float(node.args[0]):
                left = self.promote(node.args[0])
            if not self.is_float(node.args[1]):
                right = self.promote(node.args[1])
        else:
            ty = "int"
        shape = _broadcast(left_shape, right_shape)
        if self.inline or self.inline_view:
            return self.zero(ty), shape
        cond = f"({left} > {right})" if fname == "tl.maximum" else f"({left} < {right})"
        tmp = self.fresh()
        self.emit(f"var {tmp}: {ty};")
        if ty == "f32":
            self.emit(f"if (isnan({left})) {{ {tmp} := {right}; }} else {{")
            self.emit(f"  if (isnan({right})) {{ {tmp} := {left}; }} else {{")
            self.emit(f"    if ({cond}) {{ {tmp} := {left}; }} else {{ {tmp} := {right}; }}")
            self.emit("  }")
            self.emit("}")
            self.trace.append(("if", f"isnan({left})", [("assign", tmp, right, ty)],
                               [("if", f"isnan({right})", [("assign", tmp, left, ty)],
                                 [("if", cond, [("assign", tmp, left, ty)],
                                   [("assign", tmp, right, ty)])])]))
        else:
            self.emit(f"if ({cond}) {{ {tmp} := {left}; }} else {{ {tmp} := {right}; }}")
            self.trace.append(("if", cond, [("assign", tmp, left, ty)],
                               [("assign", tmp, right, ty)]))
        return tmp, shape

    def eval_reduce(self, node, fname):
        """tl.max / tl.min / tl.sum(x, axis=d)：展开成循环。

        x 必须直接来自不带掩码的 tl.load（掩码外的值在不变式里表达不了）。每个 lane 各自算一遍。
        结果与 Triton 一致，去掉被归约的那一维：一维 tile 归约成标量，二维 tile 归约成一行或一列。
        要写回二维地址，需要给结果加下标补维，而 tile 变量的下标本前端不支持。
        max / min 的不变式用有界量词；sum 的不变式用未解释函数 __sumi / __sumf。
        """
        if len(node.args) < 1:
            raise TritonError(f"{fname} 需要 (tile, axis)")
        src = node.args[0]
        axis_node = node.args[1] if len(node.args) > 1 else self.keyword(node, "axis")
        if not (isinstance(axis_node, ast.Constant) and isinstance(axis_node.value, int)
                and not isinstance(axis_node.value, bool)):
            raise TritonError(f"{fname} 的 axis 必须是整数常量")
        axis = axis_node.value
        if not isinstance(src, ast.Name):
            raise TritonError(f"{fname} 的参数必须直接是 tl.load 的结果（先赋给变量）")
        if self.is_float(src) and fname != "tl.sum":
            raise TritonError(f"{fname} 暂不支持浮点 tile：带量词的不变式在浮点理论下求解器判不了")
        if src.id not in self.loads:
            raise TritonError(f"{fname} 的参数必须直接是 tl.load 的结果（先赋给变量）")
        ptr, arg_node, mask_node, x_shape = self.loads[src.id]
        if mask_node is not None:
            raise TritonError(f"{fname} 的输入 {src.id} 带掩码：不变式里表达不了掩码外的值，"
                              f"请保证整个 tile 在界内")
        if axis < 0 or axis >= len(x_shape):
            raise TritonError(f"{fname} 的 axis={axis} 超出 tile 的维数")
        lane = f"__lane{axis}"
        if lane not in self.grid:
            raise TritonError(f"{fname} 的 axis={axis}：tile 没有这一维")
        shape = tuple(d for i, d in enumerate(x_shape) if i != axis)   # 与 Triton 一致：去掉这一维
        # 结果只依赖把 lane 换成循环变量 j 之后读到的那些元素，与被归约的 lane 无关
        ty = "f32" if self.is_float(src) else "int"
        replaying = self.inline or self.inline_view   # 内联重放：不产生语句，只给出依赖集合
        self.inline_view = True
        try:
            _ptr, index, _index_shape, offset, _peer = self.pointer_expr_peer(arg_node)
            if _peer is not None:
                raise TritonError(f"{fname} 的输入不能是别的 rank 的内存")
        finally:
            self.inline_view = False
        self.last_support = self.expr_support(index, arg_node) - {lane}
        if replaying:
            if src.id not in self.env:
                raise TritonError(f"未定义的变量 {src.id}")
            return self.zero(ty), shape
        if self.spec_mode:
            raise TritonError(f"{fname} 不能出现在规约里")
        bound = self.grid[lane]
        res, k, tmp = self.fresh(), self.fresh(), self.fresh()

        def at(var):
            return _substitute(index, {lane: var})

        if fname == "tl.sum":
            return self._sum_loop(ptr, offset, lane, bound, shape, ty, res, k, tmp, at)
        return self._minmax_loop(ptr, lane, bound, shape, fname, res, k, tmp, at)

    def _minmax_loop(self, ptr, lane, bound, shape, fname, res, k, tmp, at):
        """tl.max / tl.min 的循环：不变式用有界量词说"结果不小于（不大于）每个元素，
        且等于某个已经看过的元素或还是初始值"。"""
        is_max = fname == "tl.max"
        identity = "-2147483648" if is_max else "2147483647"
        better = ">" if is_max else "<"
        self.emit(f"var {res}: int;")
        self.emit(f"var {k}: int;")
        self.emit(f"var {tmp}: int;")
        self.emit(f"{res} := {identity};")
        self.emit(f"{k} := 0;")
        self.emit(f"while ({k} < {bound})")
        self.emit(f"  invariant 0 <= {k} && {k} <= {bound};")
        size = self.sizes.get(ptr)
        if size is not None:
            self.emit(f"  invariant forall j: int :: 0 <= j && j < {bound} ==>"
                      f" 0 <= {at('j')} - {ptr} && {at('j')} - {ptr} < {size};")
        self.emit(f"  invariant {res} {better}= {identity};")
        self.emit(f"  invariant {k} == 0 ==> {res} == {identity};")
        self.emit(f"  invariant forall j: int :: 0 <= j && j < {k} ==> {res} {better}= mem[{at('j')}];")
        # 见证：要么还是初始值（所有元素都不比它更“好”），要么等于某个已经看过的元素
        self.emit(f"  invariant {k} > 0 ==> ({res} == {identity} ||"
                  f" exists j: int :: 0 <= j && j < {k} && {res} == mem[{at('j')}]);")
        for text in self.auto_invariants({res, k, tmp}, False):
            self.emit(f"  invariant {text};")
        self.emit("{")
        start = len(self.trace)
        if size is not None:
            cond = f"0 <= {at(k)} - {ptr} && {at(k)} - {ptr} < {size}"
            self.emit(f"  assert {cond};")
            self.trace.append(("assert", ptr, cond, self.src_line))
        self.emit(f"  {tmp} := mem[{at(k)}];")
        self.trace.append(("assign", tmp, f"mem[{at(k)}]", "int"))
        self.emit(f"  if ({tmp} {better} {res}) {{ {res} := {tmp}; }}")
        self.trace.append(("if", f"({tmp} {better} {res})",
                           [("assign", res, tmp, "int")], [("assign", res, res, "int")]))
        self.emit(f"  {k} := {k} + 1;")
        self.emit("}")
        body_trace = self.trace[start:]
        del self.trace[start:]
        self.trace.append(("loop", k, bound, "1", body_trace))
        return res, shape

    def _sum_loop(self, ptr, offset, lane, bound, shape, ty, res, k, tmp, at):
        """tl.sum 的循环：res 依次加上 mem[at(0)] … mem[at(bound-1)]，不变式是 res == __sum(mem, at(0), at(0) + k)。

        __sum 是未解释函数，由两条公理刻画（见 SUM_DECLS）。公理里递归出现的位置换成另一个符号
        __sum1，循环体里 assume 桥接等式 __sum1(mem, at(0), at(0) + k) == __sum(mem, at(0), at(0) + k)：
        它只把"展开一步"用到的那个参数接上，求解器不会沿着"和的前缀"无限实例化下去。
        """
        if not _unit_step(offset, lane):
            raise TritonError("tl.sum 暂只支持地址里 lane 步长为 1 的 tile")
        mem = self.mem(ptr)
        at0 = at("0")
        sum_name, sum1_name = SUM_NAMES[ty]
        self.used_sums.add(ty)
        self.sum_ptrs.add(ptr)
        bridge = f"{sum1_name}({mem}, {at0}, {at0} + {k}) == {sum_name}({mem}, {at0}, {at0} + {k})"
        if ty == "f32":
            bridge = f"samebits({bridge.replace(' == ', ', ')})"
        self.bridges.append(bridge)
        self.emit(f"var {res}: {ty};")
        self.emit(f"var {k}: int;")
        self.emit(f"var {tmp}: {ty};")
        self.emit(f"{res} := {self.zero(ty)};")
        self.emit(f"{k} := 0;")
        self.emit(f"while ({k} < {bound})")
        self.emit(f"  invariant 0 <= {k} && {k} <= {bound};")
        size = self.sizes.get(ptr)
        if size is not None:
            self.emit(f"  invariant forall j: int :: 0 <= j && j < {bound} ==>"
                      f" 0 <= {at('j')} - {ptr} && {at('j')} - {ptr} < {size};")
        total = f"{sum_name}({mem}, {at0}, {at0} + {k})"
        self.emit(f"  invariant {f'samebits({res}, {total})' if ty == 'f32' else f'{res} == {total}'};")
        for text in self.auto_invariants({res, k, tmp}, False):
            self.emit(f"  invariant {text};")
        self.emit("{")
        start = len(self.trace)
        self.emit(f"  assume {bridge};")   # 展开一步：__sum1 在循环变量的这个参数上等于 __sum
        if size is not None:
            cond = f"0 <= {at(k)} - {ptr} && {at(k)} - {ptr} < {size}"
            self.emit(f"  assert {cond};")
            self.trace.append(("assert", ptr, cond, self.src_line))
        self.emit(f"  {tmp} := {mem}[{at(k)}];")
        self.trace.append(("assign", tmp, f"{mem}[{at(k)}]", ty))
        added = f"__fadd({res}, {tmp})" if ty == "f32" else f"{res} + {tmp}"
        self.emit(f"  {res} := {added};")
        self.trace.append(("assign", res, added, ty))
        self.emit(f"  {k} := {k} + 1;")
        self.emit("}")
        body_trace = self.trace[start:]
        del self.trace[start:]
        self.trace.append(("loop", k, bound, "1", body_trace))
        return res, shape
