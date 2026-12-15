"""Translator 的函数调用部分：tl.* 算子、规约里的 read / sum / atomic_sum、归约循环。"""

import ast
from .model import Access
from .model import SUM_NAMES
from .model import TritonError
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

    def pointer_expr(self, node):
        """把 p + off1 + off2 ... 形式的指针表达式拆成 (指针参数, 绝对地址文本, 形状)。"""
        terms = []

        def collect(n):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                collect(n.left)
                collect(n.right)
            else:
                terms.append(n)

        collect(node)
        bases = [t for t in terms if isinstance(t, ast.Name) and t.id in self.pointers]
        if len(bases) != 1:
            raise TritonError(f"指针表达式必须写成 <指针参数> + <偏移>（可多项相加），遇到 {ast.dump(node)}")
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
        return ptr, (f"({ptr} + {offset})" if parts else ptr), shape, offset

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

    # 函数名 -> 处理方法。新增内建函数时在这里登记一条。
    CALLS = {
        "tl.arange": "_call_arange",
        "tl.program_id": "_call_program_id",
        "tl.load": "_call_load",
        "tl.where": "_call_where",
        "tl.atomic_add": "_call_atomic_add",
        "tl.max": "_call_reduce",
        "tl.min": "_call_reduce",
        "tl.sum": "_call_reduce",
        "tl.full": "_call_full",
        "tl.maximum": "_call_minmax",
        "tl.minimum": "_call_minmax",
        "read": "_call_read",
        "old_read": "_call_read",
        "sum": "_call_sum",
        "atomic_sum": "_call_atomic_sum",
    }

    def eval_call(self, node):
        """函数调用：按名字分派到下面的处理方法，返回 (文本, 形状)。"""
        fname = _func_name(node.func)
        handler = self.CALLS.get(fname)
        if handler is None:
            raise TritonError(f"不支持的函数调用 {fname}")
        return getattr(self, handler)(node)

    def _call_arange(self, node):
        # 裸的 tl.arange 是一维 tile，按第 0 维取值；二维内核里只能单独用于一维的地址、掩码或值
        length = self._arange_length(node)
        return self._lane(0, length), (length,)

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
        if not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
            raise TritonError(f"{fname} 的第一个参数必须是指针参数")
        index = f"({ptr.id} + {self.arith(node.args[1])})"
        mem = self.mem(ptr.id) if fname == "read" else self.entry_mem(ptr.id)
        if fname == "read" and ptr.id in self.view_ptrs and self.inv_views:
            mem = f"{mem}_r"   # 只读视图：等于这一段开始时的内存，见 frontend._build_lane
        return f"{mem}[{index}]", ()

    def _call_load(self, node):
        if not node.args:
            raise TritonError("tl.load 缺少指针参数")
        ty = "f32" if self.is_float(node) else "int"
        if self.freeze_at_load:
            self.frozen = True
            return self.zero(ty), ()
        if self.inline_view:
            _ptr, _index, index_shape, _offset = self.pointer_expr(node.args[0])
            return self.zero(ty), index_shape
        if self.inline and self.loop_names:
            # 循环里的读取：地址可以随迭代变化，不进旁条件，只记下读了哪个指针
            self.check_poison, self.relaxed = False, True
            try:
                ptr, _index, index_shape, _offset = self.pointer_expr(node.args[0])
            finally:
                self.relaxed = False
            self.loop_loads.add(ptr)
            return self.zero(ty), index_shape
        ptr, index, index_shape, offset = self.pointer_expr(node.args[0])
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
        self.accesses.append(Access("load", ptr, index, mask, self.src_line,
                                    tuple(self.path_conds), offset, seg=self.seg))
        if self.inline:
            # 内联重放里读到的值就是 mem[地址]；写过之后再读的值算不出来
            return (self.zero(ty) if self.inline_stores else f"{self.mem(ptr)}[{index}]"), shape
        self.bounds_assert(ptr, index, mask)
        tmp = self.fresh()
        self.emit(f"var {tmp}: {ty};")
        read = f"{self.mem(ptr)}[{index}]"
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
        if len(node.args) < 2:
            raise TritonError("tl.atomic_add 需要 (指针, 值)")
        ptr, index, index_shape, offset = self.pointer_expr(node.args[0])
        value, value_shape = self.eval_arith(node.args[1])
        ty = "f32" if self.dtypes.get(ptr) == "f32" else "int"
        if ty == "f32" and not self.is_float(node.args[1]):
            value = self.promote(node.args[1])
        elif ty == "int" and self.is_float(node.args[1]):
            raise TritonError(f"tl.atomic_add 不能把浮点值加到 int 指针 {ptr} 上")
        shape = _broadcast(value_shape, index_shape)
        mask, _mask_shape = self.eval_mask(self.keyword(node, "mask"), index_shape)
        self.accesses.append(Access("atomic", ptr, index, mask, self.src_line,
                                    tuple(self.path_conds), offset, None, value, self.seg))
        if self.inline or self.inline_view:
            self.inline_stores += 1
            return self.zero(ty), shape
        self.bounds_assert(ptr, index, mask)
        tmp = self.fresh()
        self.emit(f"var {tmp}: {ty};")
        mem = self.mem(ptr)
        read, write = f"{mem}[{index}]", f"{mem}[{index}] := {tmp} + {value};"
        if mask is None:
            self.emit(f"{tmp} := {read};")
            self.emit(write)
            self.trace.append(("assign", tmp, read, ty))
        else:
            zero = self.zero(ty)
            self.emit(f"if ({mask}) {{ {tmp} := {read}; {write} }} else {{ {tmp} := {zero}; }}")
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
        if self.dtypes.get(ptr.id) == "f32":
            raise TritonError("sum(p, a, b) 暂不支持 f32 指针：浮点求和在浮点理论下求解器判不了")
        # 下界、上界是相对指针的偏移，与 read(p, off) 一致
        lo = f"({ptr.id} + {self.arith(node.args[1])})"
        hi = f"({ptr.id} + {self.arith(node.args[2])})"
        mem = self.mem(ptr.id)
        if ptr.id in self.view_ptrs:
            mem = f"{mem}_r"   # 只读视图：等于写之前的内存
        self.used_sums.add("int")
        self.sum_ptrs.add(ptr.id)
        return f"{SUM_NAMES['int'][0]}({mem}, {lo}, {hi})", ()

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
        if self.is_float(src):
            raise TritonError(f"{fname} 暂不支持浮点 tile：带量词的不变式或公理在浮点理论下求解器判不了")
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
            _ptr, index, _index_shape, offset = self.pointer_expr(arg_node)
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
        self.emit(f"  {res} := {res} + {tmp};")
        self.trace.append(("assign", res, f"{res} + {tmp}", ty))
        self.emit(f"  {k} := {k} + 1;")
        self.emit("}")
        body_trace = self.trace[start:]
        del self.trace[start:]
        self.trace.append(("loop", k, bound, "1", body_trace))
        return res, shape
