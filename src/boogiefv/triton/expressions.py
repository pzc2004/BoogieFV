"""Translator 的表达式部分：类型判定、算术 / 布尔表达式求值、有界量词。"""

import ast
import re
from .f32 import _float_text
from .model import BIN_OPS
from .model import CMP_OPS
from .model import MATH_FUNCS
from .model import TritonError
from .syntax import _broadcast
from .syntax import _func_name
from .syntax import _subscript_axis


class Expressions:
    """表达式的类型判定与求值。方法都挂在 Translator 上（见 translator.py）。
    """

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
            if isinstance(node.value, ast.Call) and _func_name(node.value.func) == "tl.arange":
                return False
            return self.is_float(node.value)   # (一维表达式)[None, :] 这样的补维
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
            if fname in ("tl.maximum", "tl.minimum", "tl.atomic_add", "tl.atomic_max",
                         "tl.atomic_min", "tl.atomic_xchg", "tl.atomic_cas", "tl.full"):
                return self.is_float(node.args[1])
            if fname in ("tl.max", "tl.min", "tl.sum", "tl.cumsum", "tl.sort", "tl.flip"):
                return self.is_float(node.args[0])
            if fname == "tl.abs":
                return self.is_float(node.args[0])
            if fname == "tl.dot":
                return self.is_float(node.args[0]) or self.is_float(node.args[1])
            if fname == "tl.zeros":
                return len(node.args) == 2 and _func_name(node.args[1]) in ("tl.float32", "tl.float64")
            if fname == "tl.zeros_like":
                return self.is_float(node.args[0])
            if fname.split(".")[-1] in MATH_FUNCS and fname.startswith("tl."):
                return self.is_float(node.args[0])
        return False

    def promote(self, node) -> str:
        """int 字面量出现在 f32 上下文里：按 Triton 的规则提升成同值的 f32。"""
        if isinstance(node, ast.Constant) and isinstance(node.value, int) \
                and not isinstance(node.value, bool):
            return _float_text(float(node.value))
        raise TritonError("int 与 f32 不能混用：整数字面量可以直接写（如 x * 2），"
                          "int 变量要先转成浮点，本前端不支持这种转换")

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

    def eval_arith(self, node):
        """算术表达式：返回 (Boogie++ 文本, 形状)。"""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, float):
                return _float_text(node.value), ()
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise TritonError(f"算术表达式中不支持常量 {node.value!r}")
            return str(node.value), ()
        if isinstance(node, ast.Name):
            if self.inv_mode:
                return self._inv_name(node.id, False)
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
            return self._arith_binop(node)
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

    def _arith_binop(self, node):
        """二元运算：int 走数学整数（可开溢出检查），f32 走 IEEE 单精度；f32 上下文里的
        int 字面量按 Triton 的规则提升。"""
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
        if op in ("div", "mod"):
            if not re.fullmatch(r"[1-9]\d*", right):
                # 编译期常量（constexpr 参数、值固定的局部变量）按定义式展开后还是常量
                right = self.inv_arith(node.right)
                if not re.fullmatch(r"[1-9]\d*", right):
                    raise TritonError(f"{op} 的除数必须是正整数常量，遇到 {right}")
            result = self._int_divmod(node.left, left, right, op)
        else:
            result = f"({left} {op} {right})"
        self.check_range(result)
        return result, _broadcast(left_shape, right_shape)

    def _const_int(self, node) -> bool:
        """编译期就能算出值的整数表达式（字面量、constexpr 参数）。"""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, int) and not isinstance(node.value, bool)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self._const_int(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult,
                                                            ast.FloorDiv, ast.Mod):
            return self._const_int(node.left) and self._const_int(node.right)
        return isinstance(node, ast.Name) and node.id in self.consts

    def _int_divmod(self, left_node, left: str, right: str, op: str) -> str:
        """Triton 的 // 与 % 按 C 的语义：商向零截断，余数与被除数同号（a % b = a - b * (a // b)）。

        Boogie++ 的 div / mod 是欧几里得语义（余数非负）。被除数非负时两者相同；被除数为负时，
        C 的商是欧几里得商加一（余数不为零时），余数是欧几里得余数减去除数。两边都是编译期
        常量时按 Python 的语义（constexpr 的 // 和 % 走 Python），与欧几里得语义一致。
        """
        if self._const_int(left_node):
            return f"({left} {op} {right})"
        floor, rem = f"({left} div {right})", f"({left} mod {right})"
        if op == "div":
            return f"ite(({left} < 0), ite(({rem} != 0), {floor} + 1, {floor}), {floor})"
        return f"ite(({left} < 0), ite(({rem} != 0), {rem} - {right}, {rem}), {rem})"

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
        """[: , None] / [None, :]：给一维 tile 补一维。

        补维的对象可以是 tl.arange 本身，也可以是 (k + tl.arange(0, BK)) 这样的一维 tile
        表达式：表达式里的裸 tl.arange 按补出来的那一维取值。
        """
        axis = _subscript_axis(node.slice)
        value = node.value
        if isinstance(value, ast.Call) and _func_name(value.func) == "tl.arange":
            length = self._arange_length(value)
            return self._lane(axis, length), ((length, 1) if axis == 0 else (1, length))
        if isinstance(value, ast.Name):
            raise TritonError("下标不能用在 tile 变量上：它会改变每个 lane 取到的元素，"
                              "本前端不支持（请直接写 tl.arange 的表达式）")
        saved = self.arange_axis
        self.arange_axis = axis
        try:
            text, shape = self.eval_arith(value)
        finally:
            self.arange_axis = saved
        if len(shape) != 1:
            raise TritonError("下标 [:, None] / [None, :] 只能用在 tl.arange 或一维 tile 表达式上")
        return text, ((shape[0], 1) if axis == 0 else (1, shape[0]))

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

    # 布尔上下文里的函数名 -> 处理方法
    BOOL_CALLS = {"all": "_call_bounded_quantifier", "any": "_call_bounded_quantifier",
                  "isnan": "_call_float_pred", "isinf": "_call_float_pred",
                  "isfinite": "_call_float_pred", "samebits": "_call_samebits"}

    def eval_bool(self, node):
        """布尔表达式：返回 (Boogie++ 文本, 形状)。"""
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return ("true" if node.value else "false"), ()
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in self.BOOL_CALLS:
            return getattr(self, self.BOOL_CALLS[node.func.id])(node)
        if isinstance(node, ast.Name):
            if self.inv_mode:
                return self._inv_name(node.id, True)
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
            return self._bool_compare(node)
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

    def _call_bounded_quantifier(self, node):
        return self.eval_quantifier(node.func.id, node)

    def _call_float_pred(self, node):
        """isnan(e) / isinf(e) / isfinite(e)：参数必须是 f32。"""
        if len(node.args) != 1 or not self.is_float(node.args[0]):
            raise TritonError(f"{node.func.id} 需要一个 f32 参数")
        text, shape = self.eval_arith(node.args[0])
        return f"{node.func.id}({text})", shape

    def _call_samebits(self, node):
        """samebits(a, b)：两个 f32 逐位相同（NaN 与自身也相同）。"""
        if len(node.args) != 2 or not all(self.is_float(arg) for arg in node.args):
            raise TritonError("samebits 需要两个 f32 参数")
        left, left_shape = self.eval_arith(node.args[0])
        right, right_shape = self.eval_arith(node.args[1])
        return f"samebits({left}, {right})", _broadcast(left_shape, right_shape)

    def _bool_compare(self, node):
        """比较：两侧都是布尔量时 == / != 展开成等价；含 f32 时 int 字面量提升。"""
        if len(node.ops) != 1:
            raise TritonError("不支持链式比较")
        op = CMP_OPS.get(type(node.ops[0]))
        if op is None:
            raise TritonError(f"不支持的比较运算符 {type(node.ops[0]).__name__}")
        if self.is_bool(node.left) and self.is_bool(node.comparators[0]):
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

    def boolean(self, node) -> str:
        return self.eval_bool(node)[0]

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

    def _inv_name(self, name, boolean):
        """barrier: 不变式里的名字：能换成定义式的局部变量换成定义式，其余局部变量拒绝。"""
        if name in self._inv_defs:
            text, kind, shape = self._inv_defs[name]
            if boolean and kind == "flag":
                return text, shape
            if not boolean and kind in ("int", "f32"):
                return text, shape
            raise TritonError(f"barrier: 里 {name} 的类型不对")
        if name in self._inv_loop_vars:
            return name, ()   # 所在循环的循环变量：同一个程序的所有 lane 走到这里时相同
        if name in self.locals:
            raise TritonError(f"barrier: 里不能引用内核里的局部变量 {name}"
                              f"（它的值依赖内存或分支，请改写成 read / old_read）")
        if name not in self.env:
            raise TritonError(f"未定义的变量 {name}")
        text, kind, shape = self.env[name]
        if boolean:
            if kind in ("flag", "formula"):
                return text, shape
            raise TritonError(f"变量 {name} 不是布尔值，不能当条件")
        if kind not in ("int", "f32"):
            raise TritonError(f"布尔变量 {name} 不能用在算术表达式里")
        return text, shape

    def eval_int_view(self, node):
        """比较运算的两侧：布尔量按 0/1 整数看待。"""
        if not self.is_bool(node):
            return self.eval_arith(node)
        if isinstance(node, ast.Constant):
            return ("1" if node.value else "0"), ()
        if isinstance(node, ast.Name):
            if self.inv_mode:
                return self._inv_name(node.id, False)
            text, kind, shape = self.env[node.id]
            if kind == "flag":
                return text, shape
        raise TritonError("布尔表达式不能直接参与比较，请先赋给变量")
