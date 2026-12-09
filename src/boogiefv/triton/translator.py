"""Translator：把内核体翻译成 Boogie++ 语句。inline=True 时不产生语句，只记录展开后的表达式。"""

import ast
import re
from .f32 import _float_text
from .model import Access, BIN_OPS, CMP_OPS, SUM_NAMES, TritonError
from .syntax import (_assigned_names, _broadcast, _func_name, _loop_header, _parse_expr,
                     _subscript_axis, _substitute, _unit_step)


class Translator:
    """把内核体翻译成 Boogie++ 语句；inline=True 时不产生语句，只记录展开后的表达式。

    每个 tile 值都表示成"第 (lane0, lane1) 个元素"的标量表达式，同时记下形状，
    用来检查广播是否合法。
    """

    def __init__(self, pointers, consts, sizes, inline=False, two_d=False,
                 freeze_at_load=False, decisions=None, overflow=None,
                 invariants=None, single_loop=True, preconditions=None,
                 disjoint_facts=None, dtypes=None, float_check=False):
        self.pointers = pointers
        self.consts = consts
        self.sizes = sizes
        self.dtypes = dict(dtypes or {})       # 指针参数名 -> "f32"（缺省是 int）
        self.view_ptrs = set()                 # ensures 里通过只读视图 mem_r / memf_r 读取的指针
        self.used_sums = set()                 # 用到的求和函数："int" / "f32"
        self.sum_ptrs = set()                  # tl.sum 的输入指针与规约里 sum(p, a, b) 的指针
        self.bridges = []                      # tl.sum 循环体里 assume 的桥接等式（只用于说明）
        self.atomic_ptrs = set()               # 被 tl.atomic_add 写入的指针
        self.atomic_total = ""                 # 原子加的总 lane 数：n_programs0 * BLOCK
        self.float_check = float_check         # 浮点溢出检查：每个浮点运算的结果必须是有限值
        self.inline = inline
        self.two_d = two_d
        # freeze_at_load：内联重放到第一次 tl.load / tl.where 为止，之后的变量不再定义。
        # requires 用它：前条件只能引用"读内存之前"就能算出来的内核变量。
        self.freeze_at_load = freeze_at_load
        self.frozen = False
        # decisions：内联重放时依次遇到 if 取哪个分支（True / False），用来逐条路径生成旁条件
        self.decisions = list(decisions or [])
        self.path_conds = []
        # overflow：(下界, 上界)。打开时每个算术运算的结果都要落在机器整数的范围内。
        self.overflow = overflow
        self.invariants = list(invariants or [])   # [(循环变量或 None, 表达式文本)]
        self.single_loop = single_loop
        self.preconditions = list(preconditions or [])   # 逐 lane 过程的前条件文本
        self.disjoint_facts = list(disjoint_facts or [])  # disjoint: 声明的区间不重叠
        self.defs = {}           # 变量名 -> (定义它的表达式, "int" | "flag")，循环入口处成立
        self.params = set()
        self.poisoned = set()      # 内联重放时跳过的循环里赋值的变量：之后不能用在地址或掩码里
        self.inline_stores = 0     # 内联重放里已经遇到几次写入
        self.tainted = set()       # 原子操作的返回值：取决于调度顺序，不能进规约
        self.loads = {}            # 变量名 -> (指针, 地址表达式节点, 掩码节点, 形状)：直接来自 tl.load 的变量
        self.support = {}          # 变量名 -> 它的值依赖哪些 (pid, lane) 变量
        self.last_support = None   # 刚算完的右值的依赖集合（tl.max / tl.min 会显式给出）
        self.inline_view = False   # 用内联方式再算一遍表达式（不产生语句）
        self.inline_env = {}       # 变量名 -> (内联文本, 形状)
        self.loop_loads = set()    # 循环体里读取过的指针
        self.loop_names = []       # 内联重放时所处的循环：循环变量与循环里赋值的变量
        self.check_poison = False  # 正在算地址、掩码或分支条件：这时不允许用上面那些变量
        self.relaxed = False       # 循环里的读取：地址可以随迭代变化，不检查
        self.spec_mode = False
        self.stmts = []       # (Boogie++ 文本, 内核源码行号)
        self.src_line = 0     # 当前正在翻译的内核语句的行号
        self.trace = []       # 执行轨迹：("assign", 变量, 表达式, "int" | "flag") / ("assert", 指针, 条件, 行号)
                              #             / ("if", 条件, then 轨迹, else 轨迹)
        self.env = {}          # Python 名字 -> (Boogie++ 文本, 'int' | 'flag' | 'formula', 形状)
        self.declared = set()
        self.temp = 0
        self.accesses = []
        self.grid = {}         # 网格变量名 -> 上界文本（__pid{k} / __lane{k}）

    # ---- 环境 ----

    def setup(self, params):
        self.params = set(params)
        for name in params:
            text = str(self.consts[name]) if name in self.consts else name
            kind = "f32" if name not in self.pointers and self.dtypes.get(name) == "f32" else "int"
            self.env[name] = (text, kind, ())
            self.inline_env[name] = (text, ())
        # 前端引入的符号量：程序号、lane 下标、启动的程序数
        for name in ("__pid0", "__pid1", "__lane0", "__lane1",
                     "n_programs0", "n_programs1"):
            self.env.setdefault(name, (name, "int", ()))

    def emit(self, line):
        if self.spec_mode:
            raise TritonError("规约里不能出现会产生临时变量的调用（如 tl.load / tl.where）")
        self.stmts.append((line, self.src_line))

    def fresh(self):
        self.temp += 1
        return f"__t{self.temp}"

    def mem(self, ptr):
        """同一种元素类型的指针共用一张内存图：地址是绝对地址，指针之间是否重叠由地址决定。"""
        return "memf" if self.dtypes.get(ptr) == "f32" else "mem"

    def old_mem(self, ptr):
        return "memf__old" if self.dtypes.get(ptr) == "f32" else "mem__old"

    def declare(self, name, ty="int"):
        if name not in self.declared:
            self.declared.add(name)
            self.emit(f"var {name}: {ty};")

    def is_float(self, node) -> bool:
        """表达式是不是 f32 值。"""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, float)
        if isinstance(node, ast.Name):
            return node.id in self.env and self.env[node.id][1] == "f32"
        if isinstance(node, ast.BinOp):
            return self.is_float(node.left) or self.is_float(node.right)
        if isinstance(node, ast.UnaryOp):
            return self.is_float(node.operand)
        if isinstance(node, ast.Subscript):
            return False
        if isinstance(node, ast.Call):
            fname = _func_name(node.func)
            if fname in ("read", "old_read"):
                return isinstance(node.args[0], ast.Name) \
                    and self.dtypes.get(node.args[0].id) == "f32"
            if fname == "tl.load":
                return bool(node.args) and self.dtypes.get(self.base_pointer(node.args[0])) == "f32"
            if fname == "sum":
                return isinstance(node.args[0], ast.Name) and self.dtypes.get(node.args[0].id) == "f32"
            if fname == "tl.where":
                return self.is_float(node.args[1]) or self.is_float(node.args[2])
            if fname in ("tl.maximum", "tl.minimum", "tl.atomic_add", "tl.full"):
                return self.is_float(node.args[1])
            if fname in ("tl.max", "tl.min", "tl.sum"):
                return self.is_float(node.args[0])
        return False

    def promote(self, node) -> str:
        """int 字面量出现在 f32 上下文里：按 Triton 的规则提升成同值的 f32。"""
        if isinstance(node, ast.Constant) and isinstance(node.value, int) \
                and not isinstance(node.value, bool):
            return _float_text(float(node.value))
        raise TritonError("int 与 f32 不能混用：整数字面量可以直接写（如 x * 2），"
                          "int 变量要先转成浮点，本前端不支持这种转换")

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

    def zero(self, ty: str) -> str:
        return "0.0" if ty == "f32" else "0"

    # ---- 类型判定 ----

    def is_bool(self, node) -> bool:
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return True
        if isinstance(node, ast.Name) and node.id in self.env:
            return self.env[node.id][1] in ("flag", "formula")
        return False

    # ---- 算术表达式：返回 (文本, 形状) ----

    def eval_arith(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                return _float_text(node.value), ()
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise TritonError(f"算术表达式中不支持常量 {node.value!r}")
            return str(node.value), ()
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise TritonError(f"未定义的变量 {node.id}")
            if self.check_poison and node.id in self.poisoned:
                raise TritonError(f"循环变量或循环里赋值的变量 {node.id} 不能用在写入地址或掩码里")
            if self.inline_view and node.id in self.inline_env:
                return self.inline_env[node.id]
            text, kind, shape = self.env[node.id]
            if kind not in ("int", "f32"):
                raise TritonError(f"布尔变量 {node.id} 不能用在算术表达式里")
            return text, shape
        if isinstance(node, ast.BinOp):
            op = BIN_OPS.get(type(node.op))
            if op is None:
                raise TritonError(f"不支持的运算符 {type(node.op).__name__}")
            left, left_shape = self.eval_arith(node.left)
            right, right_shape = self.eval_arith(node.right)
            if self.is_float(node.left) or self.is_float(node.right):
                if op in ("div", "mod"):
                    raise TritonError("浮点值不支持 // 和 %，请用 /")
                if not self.is_float(node.left):
                    left = self.promote(node.left)
                if not self.is_float(node.right):
                    right = self.promote(node.right)
                result = f"({left} {op} {right})"
                self.check_finite(result)
                return result, _broadcast(left_shape, right_shape)
            if op == "/":
                raise TritonError("整数不支持 /，请用 //")
            if op in ("div", "mod") and not re.fullmatch(r"[1-9]\d*", right):
                raise TritonError(f"{op} 的除数必须是正整数常量，遇到 {right}")
            result = f"({left} {op} {right})"
            self.check_range(result)
            return result, _broadcast(left_shape, right_shape)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            text, shape = self.eval_arith(node.operand)
            if self.is_float(node.operand):
                result = f"(0.0 - {text})"
                self.check_finite(result)
                return result, shape
            self.check_range(f"(-{text})")
            return f"(-{text})", shape
        if isinstance(node, ast.Subscript):
            return self.eval_subscript(node)
        if isinstance(node, ast.Call):
            return self.eval_call(node)
        raise TritonError(f"不支持的算术表达式 {ast.dump(node)}")

    def arith(self, node) -> str:
        return self.eval_arith(node)[0]

    def check_range(self, text):
        """溢出检查：算术结果必须落在机器整数的范围内，否则机器上的回绕值与这里的数学整数不同。"""
        if not self.overflow or self.inline or self.inline_view or self.spec_mode:
            return
        lo, hi = self.overflow
        cond = f"({lo} <= {text} && {text} < {hi})"
        self.trace.append(("assert", "溢出", cond, self.src_line))
        self.emit(f"assert {cond};")

    def check_finite(self, text):
        """浮点溢出检查：运算结果必须是有限值（不能溢出成无穷，也不能是 NaN）。"""
        if not self.float_check or self.inline or self.inline_view or self.spec_mode:
            return
        cond = f"isfinite({text})"
        self.trace.append(("assert", "浮点溢出", cond, self.src_line))
        self.emit(f"assert {cond};")

    def eval_subscript(self, node):
        axis = _subscript_axis(node.slice)
        value = node.value
        if isinstance(value, ast.Call) and _func_name(value.func) == "tl.arange":
            length = self._arange_length(value)
            return self._lane(axis, length), ((length, 1) if axis == 0 else (1, length))
        raise TritonError("下标只能用在 tl.arange 上：tile 变量的下标会改变每个 lane 取到的元素，"
                          "本前端不支持")

    def _arange_length(self, call) -> str:
        if len(call.args) != 2:
            raise TritonError("tl.arange 需要两个参数")
        start, end = call.args
        if not (isinstance(start, ast.Constant) and start.value == 0):
            raise TritonError("只支持 tl.arange(0, BLOCK)")
        return self.arith(end)

    def _lane(self, axis: int, length: str) -> str:
        name = f"__lane{axis}"
        previous = self.grid.get(name)
        if previous is None:
            self.grid[name] = length
        elif previous != length:
            raise TritonError(f"第 {axis} 维出现了两个不同的长度：{previous} 与 {length}")
        return name

    # ---- 布尔表达式：返回 (文本, 形状) ----

    def eval_bool(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return ("true" if node.value else "false"), ()
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("all", "any"):
            return self.eval_quantifier(node.func.id, node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in ("isnan", "isinf", "isfinite"):
            if len(node.args) != 1 or not self.is_float(node.args[0]):
                raise TritonError(f"{node.func.id} 需要一个 f32 参数")
            text, shape = self.eval_arith(node.args[0])
            return f"{node.func.id}({text})", shape
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "samebits":
            if len(node.args) != 2 or not all(self.is_float(arg) for arg in node.args):
                raise TritonError("samebits 需要两个 f32 参数")
            left, left_shape = self.eval_arith(node.args[0])
            right, right_shape = self.eval_arith(node.args[1])
            return f"samebits({left}, {right})", _broadcast(left_shape, right_shape)
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise TritonError(f"未定义的变量 {node.id}")
            if self.check_poison and node.id in self.poisoned:
                raise TritonError(f"循环变量或循环里赋值的变量 {node.id} 不能用在写入地址或掩码里")
            if self.inline_view and node.id in self.inline_env:
                return self.inline_env[node.id]
            text, kind, shape = self.env[node.id]
            if kind == "flag":
                return f"({text} == 1)", shape
            if kind == "formula":
                return text, shape
            raise TritonError(f"变量 {node.id} 不是布尔值，不能当条件")
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise TritonError("不支持链式比较")
            op = CMP_OPS.get(type(node.ops[0]))
            if op is None:
                raise TritonError(f"不支持的比较运算符 {type(node.ops[0]).__name__}")
            if self.is_bool(node.left) and self.is_bool(node.comparators[0]):
                # 布尔量之间只支持 == 和 !=，展开成等价
                left, left_shape = self.eval_bool(node.left)
                right, right_shape = self.eval_bool(node.comparators[0])
                same = f"(({left}) ==> ({right})) && (({right}) ==> ({left}))"
                if op == "==":
                    return f"({same})", _broadcast(left_shape, right_shape)
                if op == "!=":
                    return f"!({same})", _broadcast(left_shape, right_shape)
                raise TritonError(f"布尔量之间只支持 == 和 !=，不支持 {op}")
            left, left_shape = self.eval_int_view(node.left)
            right, right_shape = self.eval_int_view(node.comparators[0])
            if self.is_float(node.left) or self.is_float(node.comparators[0]):
                if not self.is_float(node.left):
                    left = self.promote(node.left)
                if not self.is_float(node.comparators[0]):
                    right = self.promote(node.comparators[0])
            return f"({left} {op} {right})", _broadcast(left_shape, right_shape)
        if isinstance(node, ast.BoolOp):
            op = "&&" if isinstance(node.op, ast.And) else "||"
            parts = [self.eval_bool(v) for v in node.values]
            shape = ()
            for _, part_shape in parts:
                shape = _broadcast(shape, part_shape)
            return "(" + f" {op} ".join(text for text, _ in parts) + ")", shape
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            text, shape = self.eval_bool(node.operand)
            return f"!({text})", shape
        raise TritonError(f"不支持的布尔表达式 {ast.dump(node)}")

    def boolean(self, node) -> str:
        return self.eval_bool(node)[0]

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
        out += [text for text in self.preconditions
                if not mentions(text)
                and not (writes_mem and re.search(r"\bmemf?(__old)?\b", text))]
        if writes_mem:
            out += self.disjoint_facts
        out += [f"({text} == 0 || {text} == 1)"
                for text, kind, _ in self.env.values() if kind == "flag"]
        return out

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
        is_max = fname == "tl.max"
        identity = "-2147483648" if is_max else "2147483647"
        better = ">" if is_max else "<"
        res, k, tmp = self.fresh(), self.fresh(), self.fresh()

        def at(var):
            return _substitute(index, {lane: var})

        if fname == "tl.sum":
            return self._sum_loop(ptr, offset, lane, bound, shape, ty, res, k, tmp, at)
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

    def eval_quantifier(self, kind, node):
        """all(条件 for j in range(a, b)) / any(...)：有界量词。"""
        if len(node.args) != 1 or not isinstance(node.args[0], ast.GeneratorExp):
            raise TritonError("all/any 只支持生成式：all(条件 for j in range(下界, 上界))")
        gen = node.args[0]
        if len(gen.generators) != 1 or gen.generators[0].ifs:
            raise TritonError("生成式只支持一个 for，且不带 if")
        comp = gen.generators[0]
        if not isinstance(comp.target, ast.Name):
            raise TritonError("生成式的循环变量必须是单个变量")
        var = comp.target.id
        if var in self.env:
            raise TritonError(f"量词变量 {var} 与已有变量重名")
        call = comp.iter
        if not (isinstance(call, ast.Call) and _func_name(call.func) == "range"
                and 1 <= len(call.args) <= 2):
            raise TritonError("生成式只支持 range(上界) 或 range(下界, 上界)")
        lo = self.arith(call.args[0]) if len(call.args) == 2 else "0"
        hi = self.arith(call.args[-1])
        self.env[var] = (var, "int", ())
        try:
            body, shape = self.eval_bool(gen.elt)
        finally:
            del self.env[var]
        if kind == "all":
            return f"(forall {var}: int :: {lo} <= {var} && {var} < {hi} ==> {body})", shape
        return f"(exists {var}: int :: {lo} <= {var} && {var} < {hi} && {body})", shape

    def eval_int_view(self, node):
        """比较运算的两侧：布尔量按 0/1 整数看待。"""
        if not self.is_bool(node):
            return self.eval_arith(node)
        if isinstance(node, ast.Constant):
            return ("1" if node.value else "0"), ()
        if isinstance(node, ast.Name):
            text, kind, shape = self.env[node.id]
            if kind == "flag":
                return text, shape
        raise TritonError("布尔表达式不能直接参与比较，请先赋给变量")

    # ---- 函数调用 ----

    def keyword(self, call, name):
        for kw in call.keywords:
            if kw.arg == name:
                return kw.value
        return None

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
        return ptr, f"({ptr} + {offset})", shape, offset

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

    def eval_call(self, node):
        fname = _func_name(node.func)
        if fname == "tl.arange":
            # 裸的 tl.arange 是一维 tile，按第 0 维取值；二维内核里只能单独用于一维的地址、掩码或值
            return self._lane(0, self._arange_length(node)), (self._arange_length(node),)
        if fname == "tl.program_id":
            axis = node.args[0] if node.args else self.keyword(node, "axis")
            if not (isinstance(axis, ast.Constant) and isinstance(axis.value, int)
                    and not isinstance(axis.value, bool)):
                raise TritonError("tl.program_id 的 axis 必须是整数常量")
            if axis.value not in (0, 1):
                raise TritonError("只支持 tl.program_id(axis=0) 和 axis=1")
            name = f"__pid{axis.value}"
            self.grid.setdefault(name, f"n_programs{axis.value}")
            return name, ()
        if fname in ("read", "old_read"):
            if len(node.args) != 2:
                raise TritonError(f"{fname} 需要 (指针, 偏移) 两个参数")
            ptr = node.args[0]
            if not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
                raise TritonError(f"{fname} 的第一个参数必须是指针参数")
            index = f"({ptr.id} + {self.arith(node.args[1])})"
            mem = self.mem(ptr.id) if fname == "read" else self.old_mem(ptr.id)
            if fname == "read" and ptr.id in self.view_ptrs:
                mem = f"{mem}_r"   # 只读视图：等于写之前的内存，见 _translate_kernel
            return f"{mem}[{index}]", ()
        if fname == "tl.load":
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
            mask_node = self.keyword(node, "mask")
            mask, mask_shape = self.eval_mask(mask_node, index_shape)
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
                                        tuple(self.path_conds), offset))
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
        if fname == "tl.where":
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
        if fname == "tl.atomic_add":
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
            mask, mask_shape = self.eval_mask(self.keyword(node, "mask"), index_shape)
            self.accesses.append(Access("atomic", ptr, index, mask, self.src_line,
                                        tuple(self.path_conds), offset, None, value))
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
            self.tainted.add(tmp)
            return tmp, shape
        if fname in ("tl.max", "tl.min", "tl.sum"):
            return self.eval_reduce(node, fname)
        if fname == "sum":
            if len(node.args) != 3:
                raise TritonError("sum 需要 (指针, 下界, 上界) 三个参数")
            ptr = node.args[0]
            if not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
                raise TritonError("sum 的第一个参数必须是指针参数")
            if self.is_float(node.args[1]) or self.is_float(node.args[2]):
                raise TritonError("sum 的下界和上界必须是整数")
            if self.dtypes.get(ptr.id) == "f32":
                raise TritonError("sum(p, a, b) 暂不支持 f32 指针：浮点求和在浮点理论下求解器判不了")
            ty = "int"
            # 下界、上界是相对指针的偏移，与 read(p, off) 一致
            lo = f"({ptr.id} + {self.arith(node.args[1])})"
            hi = f"({ptr.id} + {self.arith(node.args[2])})"
            mem = self.mem(ptr.id)
            if ptr.id in self.view_ptrs:
                mem = f"{mem}_r"   # 只读视图：等于写之前的内存
            self.used_sums.add(ty)
            self.sum_ptrs.add(ptr.id)
            return f"{SUM_NAMES[ty][0]}({mem}, {lo}, {hi})", ()
        if fname == "atomic_sum":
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
        if fname == "tl.full":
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
        if fname in ("tl.maximum", "tl.minimum"):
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
                # maxNum / minNum：只有一个操作数是 NaN 时返回另一个，两个都是 NaN 才返回 NaN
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
        raise TritonError(f"不支持的函数调用 {fname}")

    # ---- 语句 ----

    def grid_vars(self, text):
        """文本里出现的网格变量（__pid0 / __lane0 之类）。"""
        return {v for v in self.grid if re.search(r"\b" + v + r"\b", text)}

    def expr_support(self, text, node):
        """一个表达式依赖哪些网格变量：文本里直接出现的，加上它引用的变量的依赖。"""
        support = self.grid_vars(text)
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                support |= self.support.get(n.id, set())
        return support

    def access_support(self, acc):
        """一次访存依赖哪些网格变量：地址、掩码、到达它的路径条件。"""
        support = self.grid_vars(acc.index) | self.grid_vars(acc.mask or "")
        for cond in acc.path:
            support |= self.grid_vars(cond)
        return support

    def assign(self, name, value):
        if self.frozen:
            return
        self.last_support = None
        if (isinstance(value, ast.Call) and _func_name(value.func) == "tl.atomic_add") \
                or any(isinstance(n, ast.Name) and n.id in self.tainted for n in ast.walk(value)):
            self.tainted.add(name)   # 原子操作的返回值及其派生值不能进规约
        if self.is_bool(value):
            text, shape = self.eval_bool(value)
            if self.frozen:   # 求值时遇到了第一次读内存：这个变量不算"读内存之前"能算出来的
                return
            self.support[name] = self.expr_support(text, value)
            if self.inline:
                self.env[name] = (text, "formula", shape)
                return
            self.declare(name)
            self.emit(f"if ({text}) {{ {name} := 1; }} else {{ {name} := 0; }}")
            self.env[name] = (name, "flag", shape)
            self.trace.append(("assign", name, text, "flag"))
            self.defs[name] = (text, "flag")
            self.inline_env[name] = (self.inline_text(value, True), shape)
            return
        text, shape = self.eval_arith(value)
        if self.frozen:
            return
        from_load = isinstance(value, ast.Call) and _func_name(value.func) == "tl.load" \
            and self.accesses and self.accesses[-1].kind == "load"
        if from_load:
            self.loads[name] = (self.accesses[-1].ptr, value.args[0],
                                self.keyword(value, "mask"), shape)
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
        self.declare(name, ty)
        self.emit(f"{name} := {text};")
        self.env[name] = (name, ty, shape)
        self.trace.append(("assign", name, text, ty))
        self.defs[name] = (text, ty)
        self.inline_env[name] = (self.inline_text(value), shape)

    def inline_text(self, value, is_bool=False):
        """用内联方式再算一遍右值：变量换成定义式，读内存换成 0；不产生任何语句。"""
        self.inline_view = True
        try:
            return (self.eval_bool(value) if is_bool else self.eval_arith(value))[0]
        finally:
            self.inline_view = False

    def store(self, call):
        if self.frozen:
            return
        if len(call.args) < 2:
            raise TritonError("tl.store 需要 (指针, 值)")
        ptr, index, index_shape, offset = self.pointer_expr(call.args[0])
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
                     tuple(self.path_conds), offset, frozenset(support))
        support |= self.access_support(acc)
        acc.support = frozenset(support)
        self.accesses.append(acc)
        if self.inline:
            self.inline_stores += 1
            return
        self.bounds_assert(ptr, index, mask)
        if mask is None:
            self.emit(f"{self.mem(ptr)}[{index}] := {value};")
        else:
            self.emit(f"if ({mask}) {{ {self.mem(ptr)}[{index}] := {value}; }}")

    def block_stmts(self, stmts):
        saved, saved_trace = self.stmts, self.trace
        self.stmts, self.trace = [], []
        for stmt in stmts:
            self.stmt(stmt)
        block, block_trace = self.stmts, self.trace
        self.stmts, self.trace = saved, saved_trace
        return block, block_trace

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

    def stmt(self, node):
        if self.frozen:
            return
        self.src_line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            return  # docstring
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise TritonError("只支持给单个变量赋值")
            self.assign(node.targets[0].id, node.value)
            return
        if isinstance(node, ast.AugAssign):
            if not isinstance(node.target, ast.Name):
                raise TritonError("只支持对单个变量做增量赋值")
            op = BIN_OPS.get(type(node.op))
            if op is None:
                raise TritonError(f"不支持的增量运算符 {type(node.op).__name__}")
            self.assign(node.target.id,
                        ast.BinOp(left=node.target, op=node.op, right=node.value))
            return
        if isinstance(node, ast.For):
            var, lo, hi, step = _loop_header(node)
            assigned = _assigned_names(node.body)
            if var in assigned:
                raise TritonError(f"循环变量 {var} 不能在循环体里赋值")
            if self.inline:
                # 旁条件只重放一遍循环体：循环里的读取不参与旁条件（地址随迭代变化），
                # 循环里的写入要求地址和掩码与迭代无关；循环里赋值的变量之后不能用。
                self.poisoned |= set(assigned) | {var}
                self.env[var] = (var, "int", ())   # 循环变量在内联重放里只是一个符号名
                self.loop_names.append(set(assigned) | {var})
                for inner_stmt in node.body:
                    self.stmt(inner_stmt)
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

            writes_mem = any(isinstance(n, ast.Call) and _func_name(n.func) in ("tl.store", "tl.atomic_add")
                             for n in ast.walk(ast.Module(body=node.body, type_ignores=[])))
            inv_texts += self.auto_invariants(loop_names, writes_mem)
            self.emit(f"while ({var} < {hi_text})")
            for text in inv_texts:
                self.emit(f"  invariant {text};")
            self.emit("{")
            body_stmts, body_trace = self.block_stmts(node.body)
            self.stmts += body_stmts
            self.trace.append(("loop", var, hi_text, str(step), body_trace))
            self.src_line = node.lineno
            self.emit(f"  {var} := {var} + {step};")
            self.emit("}")
            return
        if isinstance(node, ast.If):
            if self.inline:
                if self.freeze_at_load:
                    # requires 只引用读内存之前定义的变量；分支里定义的变量在另一条路径上不存在
                    if any(isinstance(n, (ast.Assign, ast.AugAssign))
                           for branch in (node.body, node.orelse) for n in ast.walk(ast.Module(body=branch, type_ignores=[]))):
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
                for stmt in (node.body if decision else node.orelse):
                    self.stmt(stmt)
                return
            cond = self.boolean(node.test)
            then_stmts, then_trace = self.block_stmts(node.body)
            else_stmts, else_trace = self.block_stmts(node.orelse)
            self.trace.append(("if", cond, then_trace, else_trace))
            self.src_line = node.lineno
            self.emit(f"if ({cond}) {{")
            self.stmts += then_stmts
            self.emit("} else {")
            self.stmts += else_stmts
            self.emit("}")
            return
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fname = _func_name(node.value.func)
            if fname == "tl.store":
                self.store(node.value)
                return
            if fname == "tl.atomic_add":
                self.eval_call(node.value)   # 返回值丢弃
                return
            raise TritonError(f"不支持的语句调用 {fname}")
        if isinstance(node, ast.Pass):
            if not self.inline:
                self.emit("skip;")
            return
        raise TritonError(f"不支持的语句 {type(node).__name__}")
