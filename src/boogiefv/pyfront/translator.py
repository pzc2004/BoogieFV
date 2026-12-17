"""FunctionTranslator：把一个 Python 函数翻译成 Boogie++ 的过程体。

值的模型：
- int / bool 是标量，直接对应 Boogie++ 的 int / bool；
- list[int] 是"一张整数 map + 一个长度变量 a__len"，按下标读写，append 就是在 a__len 处写入再把长度加一。
  列表按值传递，没有别名：b = a、函数返回列表、把列表赋给另一个变量都不支持。

函数调用是语句（call r := f(a)），出现在表达式里时先提升成一条 call 语句，再用临时变量。
"""

import ast
import re

from ..triton.model import OVERFLOW_RANGES, SUM_NAMES
from .model import FunctionInfo, PythonError
from .syntax import (BIN_OPS, CMP_OPS, _func_name, annotation_type, assigned_names, parse_expr,
                     range_header)


class FunctionTranslator:
    """翻译一个函数体。规约与不变式用 spec_mode 翻译（不产生语句）。"""

    def __init__(self, info: FunctionInfo, functions: dict):
        self.info = info
        self.functions = functions            # 名字 -> FunctionInfo：文件里的全部顶层函数
        self.overflow = OVERFLOW_RANGES.get(info.spec["overflow"])
        self.env = {name: ty for name, ty in info.params}
        if info.ret is not None:
            self.env["result"] = info.ret
        self.declared = set(self.env)         # 参数与返回值已经在过程头里声明过
        self.stmts = []                       # (Boogie++ 文本, Python 源码行号)
        self.trace = []                       # 执行轨迹，反例重放用（见 triton/replay.py）
        self.src_line = 0
        self.defs = {}                        # 变量名 -> (定义式, 类型)，循环入口处成立
        self.temp = 0
        self.spec_mode = False
        self.used_sums = False                # 规约里用到了 sum(a, lo, hi)
        self.loop_sums = []                   # 正在翻译的不变式里出现的 sum(a, lo, hi)
        self.cond_mode = False                # 正在翻译 while 的条件：里面不能读内存或调用函数
        self.requires_texts = []
        loops = [n for n in ast.walk(ast.Module(body=info.body, type_ignores=[]))
                 if isinstance(n, (ast.While, ast.For))]
        self.single_loop = len(loops) <= 1
        loop_vars = {n.target.id for n in loops
                     if isinstance(n, ast.For) and isinstance(n.target, ast.Name)}
        for name, _ in info.spec["invariant"]:
            if name is not None and name not in loop_vars:
                raise PythonError(f"invariant 指定的循环变量 {name} 不是任何 for 循环的变量")
        if len(loops) > 1 and any(name is None for name, _ in info.spec["invariant"]):
            raise PythonError("函数有多个循环时，invariant 要写成 invariant <循环变量>: <表达式>")
        decreases = info.spec.get("decreases", [])
        for name, _ in decreases:
            if name is not None and name not in loop_vars:
                raise PythonError(f"decreases 指定的循环变量 {name} 不是任何 for 循环的变量")
        if len(loops) > 1 and any(name is None for name, _ in decreases):
            raise PythonError("函数有多个循环时，decreases 要写成 decreases <for 循环变量>: <表达式>"
                              "（while 循环只能在函数只有一个循环时写 decreases）")
        if len(decreases) > 1:
            raise PythonError("一个循环只能写一条 decreases")
        if decreases and not loops:
            raise PythonError("函数里没有循环，不能写 decreases")

    # ---- 基础设施 ----

    def emit(self, text):
        if self.spec_mode:
            raise PythonError("规约里不能出现会产生语句的调用（如函数调用）")
        self.stmts.append((text, self.src_line))

    def fresh(self):
        self.temp += 1
        return f"__t{self.temp}"

    def declare(self, name, ty):
        if name in self.declared:
            return
        self.declared.add(name)
        if ty == "int":
            self.emit(f"var {name}: int;")
        elif ty == "bool":
            self.emit(f"var {name}: bool;")
        else:
            self.emit(f"var {name}: [int]int;")
            self.emit(f"var {name}__len: int;")

    def check_range(self, text):
        """溢出检查：算术结果必须落在机器整数的范围内。"""
        if not self.overflow or self.spec_mode:
            return
        lo, hi = self.overflow
        cond = f"({lo} <= {text} && {text} < {hi})"
        self.trace.append(("assert", "溢出", cond, self.src_line))
        self.emit(f"assert {cond};")

    def spec(self, text, boolean=True):
        """翻译一条规约或不变式（Python 表达式）。"""
        self.spec_mode = True
        try:
            node = parse_expr(text)
            return self.boolean(node) if boolean else self.arith(node)[0]
        finally:
            self.spec_mode = False

    # ---- 表达式 ----

    def is_bool(self, node) -> bool:
        """表达式按类型是不是布尔值（只看结构，不求值）。"""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, bool)
        if isinstance(node, ast.Name):
            return self.env.get(node.id) == "bool"
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return True
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, ast.Not)
        if isinstance(node, ast.Call):
            fname = _func_name(node.func)
            return fname in ("all", "any") or (fname == "old" and self.is_bool(node.args[0]))
        return False

    def arith(self, node):
        """整数表达式：返回 (Boogie++ 文本, "int")。"""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise PythonError(f"不支持的常量 {node.value!r}（布尔值请用在条件里）")
            return str(node.value), "int"
        if isinstance(node, ast.Name):
            ty = self.env.get(node.id)
            if ty is None:
                raise PythonError(f"未定义的变量 {node.id}")
            if ty == "bool":
                raise PythonError(f"布尔变量 {node.id} 不能用在算术表达式里")
            if ty == "list":
                raise PythonError(f"列表 {node.id} 不能直接参与运算或赋给别的变量（按值传递，不支持别名）")
            return node.id, "int"
        if isinstance(node, ast.BinOp):
            return self._binop(node)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                text, _ = self.arith(node.operand)
                self.check_range(f"(-{text})")
                return f"(-{text})", "int"
            if isinstance(node.op, ast.UAdd):
                return self.arith(node.operand)
            raise PythonError(f"不支持的一元运算符 {type(node.op).__name__}")
        if isinstance(node, ast.Subscript):
            return self._index(node)
        if isinstance(node, ast.Call):
            return self._call_value(node)
        raise PythonError(f"不支持的表达式 {ast.dump(node)}")

    def _binop(self, node):
        op = BIN_OPS.get(type(node.op))
        if op is None:
            raise PythonError(f"不支持的运算符 {type(node.op).__name__}（整数除法请用 //）")
        left, _ = self.arith(node.left)
        right, _ = self.arith(node.right)
        if op in ("div", "mod") and not re.fullmatch(r"[1-9]\d*", right):
            raise PythonError(f"{op} 的除数必须是正整数常量，遇到 {right}")
        result = f"({left} {op} {right})"
        self.check_range(result)
        return result, "int"

    def _index(self, node):
        """a[i]：读列表元素；代码里带越界断言，规约里不带。"""
        if not (isinstance(node.value, ast.Name) and self.env.get(node.value.id) == "list"):
            raise PythonError("下标只能用在 list[int] 变量上")
        name = node.value.id
        index, _ = self.arith(node.slice)
        if not self.spec_mode:
            cond = f"(0 <= {index} && {index} < {name}__len)"
            self.trace.append(("assert", "下标越界", cond, self.src_line))
            self.emit(f"assert {cond};")
        return f"{name}[{index}]", "int"

    def _call_value(self, node):
        fname = _func_name(node.func)
        if self.cond_mode and fname not in ("len", "old", "sum", "min", "max", "abs"):
            # while 的条件文本在循环头里每轮重新求值，但读内存和函数调用会被提升成循环前的一条语句，
            # 只求值一次，语义不对；请把它们放进循环体
            raise PythonError("while 的条件里不能读内存或调用函数（它们每轮都要重新求值）："
                              "请把读取放进循环体")
        if fname == "len":
            if len(node.args) != 1 or not (isinstance(node.args[0], ast.Name)
                                           and self.env.get(node.args[0].id) == "list"):
                raise PythonError("len 的参数必须是 list[int] 变量")
            return f"{node.args[0].id}__len", "int"
        if fname == "old":
            if not self.spec_mode:
                raise PythonError("old(...) 只能出现在 ensures 里")
            if len(node.args) != 1 or self.is_bool(node.args[0]):
                raise PythonError("old(...) 里只能是整数表达式")
            return f"old({self.arith(node.args[0])[0]})", "int"
        if fname == "sum":
            # sum(a, lo, hi)：a[lo] + … + a[hi-1]，用未解释函数 __sumi（见 triton/model.py 的 SUM_DECLS）
            if not self.spec_mode or len(node.args) != 3:
                raise PythonError("sum(a, 下界, 上界) 只能出现在规约里")
            if not (isinstance(node.args[0], ast.Name) and self.env.get(node.args[0].id) == "list"):
                raise PythonError("sum 的第一个参数必须是 list[int] 变量")
            name = node.args[0].id
            lo, _ = self.arith(node.args[1])
            hi, _ = self.arith(node.args[2])
            self.used_sums = True
            self.loop_sums.append((name, lo, hi))
            return f"{SUM_NAMES['int'][0]}({name}, {lo}, {hi})", "int"
        if fname in ("min", "max", "abs"):
            return self._builtin_math(fname, node)
        if not isinstance(node.func, ast.Name):
            raise PythonError(f"不支持的方法调用 {ast.dump(node.func)}")
        info = self.functions.get(node.func.id)
        if info is None:
            raise PythonError(f"调用了未定义的函数 {node.func.id}")
        if not info.spec["ensures"]:
            raise PythonError(f"被调用的函数 {info.name} 必须写 ensures:")
        if info.ret is None:
            raise PythonError(f"函数 {info.name} 没有返回值，不能用在表达式里")
        args = self._call_args(info, node)
        tmp = self.fresh()
        self.declare(tmp, info.ret)
        self.emit(f"call {tmp} := {info.name}({', '.join(args)});")
        self.env[tmp] = info.ret
        return tmp, info.ret

    def _builtin_math(self, fname, node):
        """min(a, b) / max(a, b) / abs(x)：ite 表达式。

        代码里先把参数求值到临时变量；规约和循环条件里要求参数不读内存、不调用函数，直接内联。
        """
        arity = 1 if fname == "abs" else 2
        if node.keywords or len(node.args) != arity:
            raise PythonError(f"{fname} 需要 {arity} 个整数参数（不支持关键字参数）")
        if any(self.is_bool(arg) for arg in node.args):
            raise PythonError(f"{fname} 的参数必须是整数")
        if self.spec_mode or self.cond_mode:
            if not all(_pure(arg) for arg in node.args):
                raise PythonError(f"{fname} 在规约或循环条件里只能用于不读内存、不调用函数的表达式")
            texts = [self.arith(arg)[0] for arg in node.args]
        else:
            texts = []
            for arg in node.args:
                text, _ = self.arith(arg)
                tmp = self.fresh()
                self.declare(tmp, "int")
                self.env[tmp] = "int"
                self.emit(f"{tmp} := {text};")
                self.trace.append(("assign", tmp, text, "int"))
                texts.append(tmp)
        if fname == "abs":
            result = f"ite(({texts[0]} < 0), (-{texts[0]}), {texts[0]})"
        else:
            op = "<" if fname == "min" else ">"
            result = f"ite(({texts[0]} {op} {texts[1]}), {texts[0]}, {texts[1]})"
        self.check_range(result)
        return result, "int"

    def _call_args(self, info, node) -> list:
        if node.keywords:
            raise PythonError("不支持关键字参数")
        if len(node.args) != len(info.params):
            raise PythonError(f"函数 {info.name} 需要 {len(info.params)} 个参数，调用给了 {len(node.args)} 个")
        args = []
        for arg, (pname, pty) in zip(node.args, info.params):
            if pty == "bool":
                if not self.is_bool(arg):
                    raise PythonError(f"函数 {info.name} 的参数 {pname} 是 bool，实参不是布尔表达式")
                args.append(self.boolean(arg))
            elif pty == "int":
                args.append(self.arith(arg)[0])
            else:
                if not (isinstance(arg, ast.Name) and self.env.get(arg.id) == "list"):
                    raise PythonError(f"函数 {info.name} 的参数 {pname} 是 list[int]，实参必须是列表变量")
                args += [arg.id, f"{arg.id}__len"]
        return args

    def boolean(self, node) -> str:
        """布尔表达式：返回 Boogie++ 文本。"""
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return "true" if node.value else "false"
        if isinstance(node, ast.Name):
            ty = self.env.get(node.id)
            if ty is None:
                raise PythonError(f"未定义的变量 {node.id}")
            if ty != "bool":
                raise PythonError(f"变量 {node.id} 不是布尔值，不能当条件")
            return node.id
        if isinstance(node, ast.Compare):
            return self._compare(node)
        if isinstance(node, ast.BoolOp):
            op = "&&" if isinstance(node.op, ast.And) else "||"
            return "(" + f" {op} ".join(self.boolean(v) for v in node.values) + ")"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"!({self.boolean(node.operand)})"
        if isinstance(node, ast.Call):
            fname = _func_name(node.func)
            if fname in ("all", "any"):
                return self._quantifier(fname, node)
            if fname == "old":
                if not self.spec_mode:
                    raise PythonError("old(...) 只能出现在 ensures 里")
                if len(node.args) != 1 or not self.is_bool(node.args[0]):
                    raise PythonError("old(...) 里只能是布尔表达式")
                return f"old({self.boolean(node.args[0])})"
        raise PythonError(f"不支持的布尔表达式 {ast.dump(node)}")

    def _compare(self, node) -> str:
        if len(node.ops) != 1:
            raise PythonError("不支持链式比较")
        op = CMP_OPS.get(type(node.ops[0]))
        if op is None:
            raise PythonError(f"不支持的比较运算符 {type(node.ops[0]).__name__}")
        left, right = node.left, node.comparators[0]
        if self.is_bool(left) and self.is_bool(right):
            if op not in ("==", "!="):
                raise PythonError("布尔量之间只支持 == 和 !=")
            return f"({self.boolean(left)} {op} {self.boolean(right)})"
        return f"({self.arith(left)[0]} {op} {self.arith(right)[0]})"

    def _quantifier(self, kind, node) -> str:
        """all(条件 for j in range(a, b)) / any(...)：有界量词。"""
        if len(node.args) != 1 or not isinstance(node.args[0], ast.GeneratorExp):
            raise PythonError("all/any 只支持生成式：all(条件 for j in range(下界, 上界))")
        gen = node.args[0]
        if len(gen.generators) != 1 or gen.generators[0].ifs:
            raise PythonError("生成式只支持一个 for，且不带 if")
        comp = gen.generators[0]
        if not isinstance(comp.target, ast.Name):
            raise PythonError("生成式的循环变量必须是单个变量")
        var = comp.target.id
        if var in self.env:
            raise PythonError(f"量词变量 {var} 与已有变量重名")
        call = comp.iter
        if not (isinstance(call, ast.Call) and _func_name(call.func) == "range"
                and 1 <= len(call.args) <= 2):
            raise PythonError("生成式只支持 range(上界) 或 range(下界, 上界)")
        lo = self.arith(call.args[0])[0] if len(call.args) == 2 else "0"
        hi = self.arith(call.args[-1])[0]
        self.env[var] = "int"
        try:
            body = self.boolean(gen.elt)
        finally:
            del self.env[var]
        if kind == "all":
            return f"(forall {var}: int :: {lo} <= {var} && {var} < {hi} ==> {body})"
        return f"(exists {var}: int :: {lo} <= {var} && {var} < {hi} && {body})"

    # ---- 语句 ----

    def block(self, stmts):
        """翻译一个语句块，返回 (语句列表, 轨迹)，不混进外层。"""
        saved_stmts, saved_trace = self.stmts, self.trace
        self.stmts, self.trace = [], []
        for stmt in stmts:
            self.stmt(stmt)
        block, block_trace = self.stmts, self.trace
        self.stmts, self.trace = saved_stmts, saved_trace
        return block, block_trace

    def stmt(self, node):
        self.src_line = getattr(node, "lineno", 0)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            return self._assign(node)
        if isinstance(node, ast.AugAssign):
            return self._aug_assign(node)
        if isinstance(node, ast.If):
            return self._if(node)
        if isinstance(node, ast.While):
            return self._while(node)
        if isinstance(node, ast.For):
            return self._for(node)
        if isinstance(node, ast.Return):
            return self._return(node)
        if isinstance(node, ast.Assert):
            return self._assert(node)
        if isinstance(node, ast.Pass):
            return self.emit("skip;")
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            return self._expr_call(node.value)
        raise PythonError(f"不支持的语句 {type(node).__name__}")

    def _assign(self, node):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if isinstance(node, ast.Assign) and len(targets) > 1:
            return self._assign_each(targets, node.value)         # a = b = e：一个值，逐个目标
        target = targets[0]
        if isinstance(target, ast.Tuple) and isinstance(node, ast.Assign):
            if not isinstance(node.value, ast.Tuple):
                raise PythonError("元组赋值右边也必须是元组（如 a, b = b, a）")
            return self._assign_each(target.elts, node.value.elts)   # a, b = e1, e2
        if isinstance(target, ast.Name):
            declared = annotation_type(node.annotation) if isinstance(node, ast.AnnAssign) else None
            if declared is None and isinstance(node, ast.AnnAssign):
                raise PythonError("只支持 int、bool、list[int] 三种类型标注")
            return self._assign_name(target.id, node.value, declared)
        if isinstance(target, ast.Subscript) and isinstance(node, ast.Assign):
            return self._assign_index(target, node.value)
        raise PythonError("只支持给单个变量或列表元素赋值")

    def _assign_each(self, targets, values):
        """a = b = e 与 a, b = e1, e2：先把右边的每个值求值到临时变量，再从左到右逐个赋值
        （Python 先求值右边；a, b = b, a 不会互相覆盖）。values 是单个表达式时表示链式赋值。"""
        single = not isinstance(values, list)
        if single:
            values = [values]
        elif len(values) != len(targets):
            raise PythonError(f"赋值左右两边的个数不一致：{len(targets)} 个目标，{len(values)} 个值")
        temps = []
        for value in values:
            if isinstance(value, ast.List):
                raise PythonError("列表不能放在多重赋值或元组赋值的右边")
            if self.is_bool(value):
                ty, text = "bool", self.boolean(value)
            else:
                ty, text = "int", self.arith(value)[0]
            tmp = self.fresh()
            self.declare(tmp, ty)
            self.env[tmp] = ty
            self.emit(f"{tmp} := {text};")
            self.trace.append(("assign", tmp, text, "flag" if ty == "bool" else "int"))
            temps.append(tmp)
        if single:
            temps = temps * len(targets)
        for target, tmp in zip(targets, temps):
            if isinstance(target, ast.Name):
                self._assign_name(target.id, ast.Name(id=tmp), None)
            elif isinstance(target, ast.Subscript):
                self._assign_index(target, ast.Name(id=tmp))
            else:
                raise PythonError("只支持给单个变量或列表元素赋值")

    def _assign_name(self, name, value, declared):
        if name == "result":
            raise PythonError("返回值请用 return 给出")
        if isinstance(value, ast.List):
            if declared not in (None, "list"):
                raise PythonError(f"变量 {name} 标注为 {declared}，右侧是列表")
            return self._assign_list(name, value)
        if self.is_bool(value):
            ty, text = "bool", self.boolean(value)
        else:
            ty, text = "int", self.arith(value)[0]
        if declared is not None and declared != ty:
            raise PythonError(f"变量 {name} 标注为 {declared}，右侧是 {ty}")
        if self.env.get(name, ty) != ty:
            raise PythonError(f"变量 {name} 的类型与之前不一致")
        self.env[name] = ty
        self.declare(name, ty)
        self.emit(f"{name} := {text};")
        self.trace.append(("assign", name, text, "flag" if ty == "bool" else "int"))
        self.defs[name] = (text, ty)

    def _assign_list(self, name, value):
        """a = [e1, …, en]：先求值各元素，再逐个写入，最后设长度。"""
        if self.env.get(name, "list") != "list":
            raise PythonError(f"变量 {name} 的类型与之前不一致")
        self.env[name] = "list"
        self.declare(name, "list")
        temps = []
        for element in value.elts:
            text, _ = self.arith(element)
            tmp = self.fresh()
            self.declare(tmp, "int")
            self.emit(f"{tmp} := {text};")
            temps.append(tmp)
        for i, tmp in enumerate(temps):
            self.emit(f"{name}[{i}] := {tmp};")
        self.emit(f"{name}__len := {len(temps)};")
        self.trace.append(("assign", name,
                           name + "".join(f"[{i} := {tmp}]" for i, tmp in enumerate(temps)), "map"))
        self.trace.append(("assign", f"{name}__len", str(len(temps)), "int"))
        self.defs.pop(name, None)
        self.defs.pop(f"{name}__len", None)

    def _assign_index(self, target, value):
        """a[i] = v：先断言下标在界内，再写入。"""
        if not (isinstance(target.value, ast.Name) and self.env.get(target.value.id) == "list"):
            raise PythonError("下标只能用在 list[int] 变量上")
        name = target.value.id
        index, _ = self.arith(target.slice)
        cond = f"(0 <= {index} && {index} < {name}__len)"
        self.trace.append(("assert", "下标越界", cond, self.src_line))
        self.emit(f"assert {cond};")
        text, _ = self.arith(value)
        self.emit(f"{name}[{index}] := {text};")
        self.trace.append(("assign", name, f"{name}[{index} := {text}]", "map"))
        self.defs.pop(name, None)

    def _aug_assign(self, node):
        if type(node.op) not in BIN_OPS:
            raise PythonError(f"不支持的增量运算符 {type(node.op).__name__}")
        target = node.target
        if isinstance(target, ast.Name):
            value = ast.BinOp(left=ast.Name(target.id, ctx=ast.Load()), op=node.op, right=node.value)
            return self._assign_name(target.id, value, None)
        if isinstance(target, ast.Subscript):
            read = ast.Subscript(value=target.value, slice=target.slice, ctx=ast.Load())
            return self._assign_index(target, ast.BinOp(left=read, op=node.op, right=node.value))
        raise PythonError("只支持对单个变量或列表元素做增量赋值")

    def _if(self, node):
        cond = self.boolean(node.test)
        then_stmts, then_trace = self.block(node.body)
        else_stmts, else_trace = self.block(node.orelse)
        self.trace.append(("if", cond, then_trace, else_trace))
        self.emit(f"if ({cond}) {{")
        self.stmts += then_stmts
        self.emit("} else {")
        self.stmts += else_stmts
        self.emit("}")

    def _loop_invariants(self, var, assigned) -> list:
        """循环不变式：docstring 里给的和自动补的。"""
        hints = [text for name, text in self.info.spec["invariant"]
                 if name == var or (name is None and self.single_loop)]
        loop_names = set(assigned) | ({var} if var else set())

        def mentions(text):
            return bool(loop_names & set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)))

        self.loop_sums = []
        out = [self.spec(text) for text in hints]
        sums = self.loop_sums
        for name, (text, ty) in self.defs.items():
            if name in loop_names or mentions(text):
                continue
            if ty == "bool":
                out.append(f"((({text})) ==> ({name})) && (({name}) ==> (({text})))")
            else:
                out.append(f"({name} == {text})")
        out += [text for text in self.requires_texts if not mentions(text)]
        return out or ["true"], sums

    def _decreases_hint(self, var):
        """docstring 里给这个循环写的 decreases（整数表达式）；没写返回 None。"""
        for name, text in self.info.spec.get("decreases", []):
            if name == var or (name is None and self.single_loop):
                node = parse_expr(text)
                if self.is_bool(node):
                    raise PythonError(f"decreases 的表达式必须是整数：{text}")
                return self.spec(text, boolean=False)
        return None

    def sum_bridges(self, sums):
        """不变式里的 sum(a, lo, hi)：循环体开头 assume 桥接等式 __sumi1(a, lo, hi) == __sumi(a, lo, hi)。

        公理把 __sumi(m, lo, hi) 展开成 __sumi1(m, lo, hi - 1) + m[hi - 1]；桥接等式只把"展开一步"
        用到的那个参数接上，求解器不会沿着"和的前缀"无限展开下去（见 triton/translator.py 的 _sum_loop）。
        """
        sum_name, sum1_name = SUM_NAMES["int"]
        return [f"assume {sum1_name}({name}, {lo}, {hi}) == {sum_name}({name}, {lo}, {hi});"
                for name, lo, hi in sums]

    def _while(self, node):
        self.cond_mode = True
        try:
            cond = self.boolean(node.test)
        finally:
            self.cond_mode = False
        invariants, sums = self._loop_invariants(None, assigned_names(node.body))
        variant = self._decreases_hint(None)
        self.emit(f"while ({cond})")
        for text in invariants:
            self.emit(f"  invariant {text};")
        if variant:
            self.emit(f"  decreases {variant};")
        self.emit("{")
        for bridge in self.sum_bridges(sums):
            self.emit(bridge)
        body_stmts, body_trace = self.block(node.body)
        self.stmts += body_stmts
        self.emit("}")
        self.trace.append(("while", cond, None, body_trace))

    def _for(self, node):
        var, lo, hi, step = range_header(node)
        assigned = assigned_names(node.body)
        if var in assigned:
            raise PythonError(f"循环变量 {var} 不能在循环体里赋值")
        self.env[var] = "int"
        self.declare(var, "int")
        lo_text, hi_text = self.arith(lo)[0], self.arith(hi)[0]
        for name in assigned + [var]:
            if re.search(r"\b" + re.escape(name) + r"\b", lo_text + " " + hi_text):
                raise PythonError(f"range 的边界不能依赖循环里会变的量 {name}")
        self.emit(f"{var} := {lo_text};")
        self.trace.append(("assign", var, lo_text, "int"))
        # 循环变量取到的值：lo, lo + step, …，直到不小于 hi。空区间（lo >= hi）时停在 lo。
        # 写成 i == lo || (lo <= i < hi + step)，步长大于 1 时再加 (i - lo) mod step == 0。
        inside = f"({lo_text} <= {var} && {var} < {hi_text} + {step})"
        if step > 1:
            inside = f"({inside} && (({var} - {lo_text}) mod {step}) == 0)"
        invariants = [f"({var} == {lo_text} || {inside})"]
        loop_invariants, sums = self._loop_invariants(var, assigned)
        invariants += loop_invariants
        # range 的上界不依赖循环里会变的量（上面检查过），所以 hi - 循环变量 每轮严格减 step：
        # for 循环不用写 decreases 就证明终止
        variant = self._decreases_hint(var) or f"({hi_text} - {var})"
        self.emit(f"while ({var} < {hi_text})")
        for text in invariants:
            self.emit(f"  invariant {text};")
        self.emit(f"  decreases {variant};")
        self.emit("{")
        for bridge in self.sum_bridges(sums):
            self.emit(bridge)
        body_stmts, body_trace = self.block(node.body)
        self.stmts += body_stmts
        self.src_line = node.lineno
        self.emit(f"  {var} := {var} + {step};")
        self.emit("}")
        self.trace.append(("while", f"{var} < {hi_text}",
                           ("assign", var, f"{var} + {step}", "int"), body_trace))

    def _return(self, node):
        if node.value is None:
            if self.info.ret is not None:
                raise PythonError(f"函数 {self.info.name} 需要返回值")
            return
        if self.info.ret is None:
            raise PythonError(f"函数 {self.info.name} 没有返回值")
        ty = self.info.ret
        text = self.boolean(node.value) if ty == "bool" else self.arith(node.value)[0]
        self.emit(f"result := {text};")
        self.trace.append(("assign", "result", text, "flag" if ty == "bool" else "int"))

    def _assert(self, node):
        text = self.boolean(node.test)
        self.trace.append(("assert", "断言", text, node.lineno))
        self.emit(f"assert {text};")

    def _expr_call(self, call):
        if isinstance(call.func, ast.Attribute) and call.func.attr == "append" \
                and isinstance(call.func.value, ast.Name) \
                and self.env.get(call.func.value.id) == "list":
            name = call.func.value.id
            if len(call.args) != 1 or call.keywords:
                raise PythonError("append 需要一个参数")
            text, _ = self.arith(call.args[0])
            self.emit(f"{name}[{name}__len] := {text};")
            self.emit(f"{name}__len := {name}__len + 1;")
            self.trace.append(("assign", name, f"{name}[{name}__len := {text}]", "map"))
            self.trace.append(("assign", f"{name}__len", f"{name}__len + 1", "int"))
            self.defs.pop(name, None)
            self.defs.pop(f"{name}__len", None)
            return
        if isinstance(call.func, ast.Name):
            info = self.functions.get(call.func.id)
            if info is None:
                raise PythonError(f"调用了未定义的函数 {call.func.id}")
            if not info.spec["ensures"]:
                raise PythonError(f"被调用的函数 {info.name} 必须写 ensures:")
            if info.ret is not None:
                raise PythonError(f"函数 {info.name} 的返回值没有被使用")
            self.emit(f"call {info.name}({', '.join(self._call_args(info, call))});")
            return
        raise PythonError(f"不支持的语句调用 {ast.dump(call.func)}")


def _pure(node) -> bool:
    """表达式里没有读内存（下标）和函数调用。"""
    return not any(isinstance(n, (ast.Call, ast.Subscript)) for n in ast.walk(node))
