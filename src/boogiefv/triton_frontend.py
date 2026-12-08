"""Triton 子集前端：把 @triton.jit 内核翻译成 Boogie++ 的逐 lane 过程与旁条件。

思路：一个 Triton 内核对所有 lane 的行为是"同一个标量程序作用在不同的 lane 下标上"。
所以前端引入一个符号 lane（以及符号 pid），把 tile 值都取成"第 lane 个元素"，
内核体就变成一段标量代码，可以直接交给 Boogie++ 的 wp/VC/Z3 验证。
"所有 lane 合起来也对"由自动生成的旁条件保证：
  - 不同 (pid, lane) 的写入下标互不相同（否则互相覆盖，逐 lane 结论不成立）；
  - 输出区间里的每个下标都被某个 (pid, lane) 写到（覆盖性）；
  - 同一指针上，其他 lane 的写入不会影响本 lane 的读取（读写独立）。

v1 支持的子集：
- 参数：指针（默认按 _ptr 后缀识别，或用 pointers: 列出）、int 标量、
  tl.constexpr 常量（必须用 const: 给出具体值，覆盖性证明需要）。
- 语句：赋值、if/else、tl.load、tl.store、tl.where、pass。
- 表达式：+ - *、一元负号、比较、and/or/not、tl.program_id(axis=0)、tl.arange(0, BLOCK)。
- 规约写在 docstring 里：requires / ensures / assumes / size / const / pointers，
  其中 read(p, off) / old_read(p, off) 表示读 p+off 处的元素。
- 每个指针参数最多写一次；旁条件生成要求内核体没有分支（逐 lane 过程本身允许 if/else）。
"""
import ast
import re
from dataclasses import dataclass, field

from .speclock import SpecLockError, source_hash, triton_spec_hash
from .vcgen import VC
from .verify import Report, verify_source


class TritonError(Exception):
    pass


@dataclass
class Access:
    kind: str            # 'load' | 'store'
    ptr: str             # 指针参数名
    index: str           # 绝对地址表达式（Boogie++ 文本）
    mask: str | None     # 启用条件（Boogie++ 布尔文本），无掩码时为 None


@dataclass
class TritonProgram:
    name: str
    procedures: list = field(default_factory=list)   # [(过程名, Boogie++ 源码)]
    notes: list = field(default_factory=list)        # 信任边界与未验证项
    spec: dict = field(default_factory=dict)         # docstring 里解析出的规约


SPEC_KEYS = {"requires", "ensures", "assumes", "size", "const", "pointers"}
BIN_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}
CMP_OPS = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
           ast.Eq: "==", ast.NotEq: "!="}


def _func_name(func) -> str:
    if isinstance(func, ast.Attribute):
        base = func.value.id if isinstance(func.value, ast.Name) else "?"
        return f"{base}.{func.attr}"
    if isinstance(func, ast.Name):
        return func.id
    return "?"


def _is_triton_jit(decorator) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    return isinstance(target, ast.Attribute) and target.attr == "jit"


def _is_constexpr(annotation) -> bool:
    return (isinstance(annotation, ast.Attribute) and annotation.attr == "constexpr"
            and isinstance(annotation.value, ast.Name) and annotation.value.id == "tl")


def find_kernel(tree) -> ast.FunctionDef:
    kernels = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and any(_is_triton_jit(d) for d in n.decorator_list)]
    if len(kernels) != 1:
        raise TritonError("需要恰好一个 @triton.jit 内核")
    return kernels[0]


def parse_spec(doc: str) -> dict:
    spec = {"requires": [], "ensures": [], "assumes": [], "size": {}, "const": {},
            "pointers": None}
    for raw in (doc or "").splitlines():
        line = raw.strip()
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key, rest = key.strip(), rest.strip()
        if key not in SPEC_KEYS:
            continue
        if key in ("requires", "ensures", "assumes"):
            spec[key].append(rest)
        elif key in ("size", "const"):
            if "=" not in rest:
                raise TritonError(f"{key}: 行需要写成 名字 = 表达式")
            name, expr = rest.split("=", 1)
            name, expr = name.strip(), expr.strip()
            spec[key][name] = int(expr) if key == "const" else expr
        else:
            spec["pointers"] = rest.replace(",", " ").split()
    return spec


class Translator:
    """把内核体翻译成 Boogie++ 语句；inline=True 时不产生语句，只记录展开后的表达式。"""

    def __init__(self, pointers, consts, sizes, inline=False):
        self.pointers = pointers
        self.consts = consts
        self.sizes = sizes
        self.inline = inline
        self.spec_mode = False
        self.stmts = []
        self.env = {}          # Python 名字 -> (Boogie++ 文本, 'int' | 'flag' | 'formula')
        self.declared = set()
        self.temp = 0
        self.accesses = []
        self.block = None      # tl.arange 的上界文本

    # ---- 环境 ----

    def setup(self, params):
        for name in params:
            if name in self.consts:
                self.env[name] = (str(self.consts[name]), "int")
            else:
                self.env[name] = (name, "int")
        # 前端引入的符号量：程序号、lane 下标、启动的程序数
        for name in ("__pid", "__lane", "n_programs"):
            self.env.setdefault(name, (name, "int"))

    def emit(self, line):
        if self.spec_mode:
            raise TritonError("规约里不能出现会产生临时变量的调用（如 tl.load / tl.where）")
        self.stmts.append(line)

    def fresh(self):
        self.temp += 1
        return f"__t{self.temp}"

    def mem(self, ptr):
        return f"mem_{ptr}"

    def old_mem(self, ptr):
        return f"mem_{ptr}__old"

    def declare(self, name):
        if name not in self.declared:
            self.declared.add(name)
            self.emit(f"var {name}: int;")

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

    # ---- 表达式 ----

    def arith(self, node) -> str:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise TritonError(f"算术表达式中不支持常量 {node.value!r}")
            return str(node.value)
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise TritonError(f"未定义的变量 {node.id}")
            text, kind = self.env[node.id]
            if kind != "int":
                raise TritonError(f"布尔变量 {node.id} 不能用在算术表达式里")
            return text
        if isinstance(node, ast.BinOp):
            op = BIN_OPS.get(type(node.op))
            if op is None:
                raise TritonError(f"不支持的运算符 {type(node.op).__name__}")
            return f"({self.arith(node.left)} {op} {self.arith(node.right)})"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return f"(-{self.arith(node.operand)})"
        if isinstance(node, ast.Call):
            return self.call_arith(node)
        raise TritonError(f"不支持的算术表达式 {ast.dump(node)}")

    def boolean(self, node) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return "true" if node.value else "false"
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise TritonError(f"未定义的变量 {node.id}")
            text, kind = self.env[node.id]
            if kind == "flag":
                return f"({text} == 1)"
            if kind == "formula":
                return text
            raise TritonError(f"变量 {node.id} 不是布尔值，不能当条件")
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise TritonError("不支持链式比较")
            op = CMP_OPS.get(type(node.ops[0]))
            if op is None:
                raise TritonError(f"不支持的比较运算符 {type(node.ops[0]).__name__}")
            return f"({self.int_view(node.left)} {op} {self.int_view(node.comparators[0])})"
        if isinstance(node, ast.BoolOp):
            op = "&&" if isinstance(node.op, ast.And) else "||"
            return "(" + f" {op} ".join(self.boolean(v) for v in node.values) + ")"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"!({self.boolean(node.operand)})"
        raise TritonError(f"不支持的布尔表达式 {ast.dump(node)}")

    def int_view(self, node) -> str:
        """比较运算的两侧：布尔量按 0/1 整数看待。"""
        if not self.is_bool(node):
            return self.arith(node)
        if isinstance(node, ast.Constant):
            return "1" if node.value else "0"
        if isinstance(node, ast.Name):
            text, kind = self.env[node.id]
            if kind == "flag":
                return text
        raise TritonError("布尔表达式不能直接参与比较，请先赋给变量")

    def keyword(self, call, name):
        for kw in call.keywords:
            if kw.arg == name:
                return kw.value
        return None

    def pointer_expr(self, node):
        """把 p + off 形式的指针表达式拆成 (指针参数, 绝对地址文本)。"""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            for base, off in ((node.left, node.right), (node.right, node.left)):
                if isinstance(base, ast.Name) and base.id in self.pointers:
                    return base.id, f"({base.id} + {self.arith(off)})"
        raise TritonError(f"指针表达式必须写成 <指针参数> + <偏移>，遇到 {ast.dump(node)}")

    def bounds_assert(self, ptr, index, mask):
        size = self.sizes.get(ptr)
        if size is None:
            return
        cond = f"(0 <= {index} - {ptr} && {index} - {ptr} < {size})"
        self.emit(f"assert {cond};" if mask is None else f"assert ({mask}) ==> {cond};")

    def call_arith(self, node) -> str:
        fname = _func_name(node.func)
        if fname == "tl.arange":
            if len(node.args) != 2:
                raise TritonError("tl.arange 需要两个参数")
            start, end = node.args
            if not (isinstance(start, ast.Constant) and start.value == 0):
                raise TritonError("v1 只支持 tl.arange(0, BLOCK)")
            block = self.arith(end)
            if self.block is None:
                self.block = block
            elif self.block != block:
                raise TritonError("出现了多个不同的 lane 长度")
            return "__lane"
        if fname == "tl.program_id":
            axis = node.args[0] if node.args else self.keyword(node, "axis")
            if not (isinstance(axis, ast.Constant) and isinstance(axis.value, int)
                    and not isinstance(axis.value, bool)):
                raise TritonError("tl.program_id 的 axis 必须是整数常量")
            if axis.value != 0:
                raise TritonError("v1 只支持 tl.program_id(axis=0)")
            return "__pid"
        if fname in ("read", "old_read"):
            if len(node.args) != 2:
                raise TritonError(f"{fname} 需要 (指针, 偏移) 两个参数")
            ptr = node.args[0]
            if not (isinstance(ptr, ast.Name) and ptr.id in self.pointers):
                raise TritonError(f"{fname} 的第一个参数必须是指针参数")
            index = f"({ptr.id} + {self.arith(node.args[1])})"
            mem = self.mem(ptr.id) if fname == "read" else self.old_mem(ptr.id)
            return f"{mem}[{index}]"
        if fname == "tl.load":
            if not node.args:
                raise TritonError("tl.load 缺少指针参数")
            ptr, index = self.pointer_expr(node.args[0])
            mask_node = self.keyword(node, "mask")
            mask = self.boolean(mask_node) if mask_node is not None else None
            other_node = self.keyword(node, "other")
            other = self.arith(other_node) if other_node is not None else "0"
            self.accesses.append(Access("load", ptr, index, mask))
            if self.inline:
                return "0"
            self.bounds_assert(ptr, index, mask)
            tmp = self.fresh()
            self.emit(f"var {tmp}: int;")
            if mask is None:
                self.emit(f"{tmp} := {self.mem(ptr)}[{index}];")
            else:
                self.emit(f"if ({mask}) {{ {tmp} := {self.mem(ptr)}[{index}]; }}"
                          f" else {{ {tmp} := {other}; }}")
            return tmp
        if fname == "tl.where":
            if len(node.args) != 3:
                raise TritonError("tl.where 需要 (条件, 真值, 假值)")
            cond = self.boolean(node.args[0])
            left = self.arith(node.args[1])
            right = self.arith(node.args[2])
            if self.inline:
                return "0"
            tmp = self.fresh()
            self.emit(f"var {tmp}: int;")
            self.emit(f"if ({cond}) {{ {tmp} := {left}; }} else {{ {tmp} := {right}; }}")
            return tmp
        raise TritonError(f"不支持的函数调用 {fname}")

    # ---- 语句 ----

    def assign(self, name, value):
        if self.is_bool(value):
            text = self.boolean(value)
            if self.inline:
                self.env[name] = (text, "formula")
                return
            self.declare(name)
            self.emit(f"if ({text}) {{ {name} := 1; }} else {{ {name} := 0; }}")
            self.env[name] = (name, "flag")
            return
        text = self.arith(value)
        if self.inline:
            self.env[name] = (text, "int")
            return
        self.declare(name)
        self.emit(f"{name} := {text};")
        self.env[name] = (name, "int")

    def store(self, call):
        if len(call.args) < 2:
            raise TritonError("tl.store 需要 (指针, 值)")
        ptr, index = self.pointer_expr(call.args[0])
        value = self.arith(call.args[1])
        mask_node = self.keyword(call, "mask")
        mask = self.boolean(mask_node) if mask_node is not None else None
        self.accesses.append(Access("store", ptr, index, mask))
        if self.inline:
            return
        self.bounds_assert(ptr, index, mask)
        if mask is None:
            self.emit(f"{self.mem(ptr)}[{index}] := {value};")
        else:
            self.emit(f"if ({mask}) {{ {self.mem(ptr)}[{index}] := {value}; }}")

    def block_text(self, stmts):
        saved, self.stmts = self.stmts, []
        for stmt in stmts:
            self.stmt(stmt)
        text = "\n".join(self.stmts)
        self.stmts = saved
        return text

    def stmt(self, node):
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
        if isinstance(node, ast.If):
            if self.inline:
                raise TritonError("v1 的旁条件生成要求内核体没有分支")
            cond = self.boolean(node.test)
            then_text = self.block_text(node.body)
            else_text = self.block_text(node.orelse)
            self.emit(f"if ({cond}) {{\n{then_text}\n}} else {{\n{else_text}\n}}")
            return
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fname = _func_name(node.value.func)
            if fname == "tl.store":
                self.store(node.value)
                return
            raise TritonError(f"不支持的语句调用 {fname}")
        if isinstance(node, ast.Pass):
            if not self.inline:
                self.emit("skip;")
            return
        raise TritonError(f"不支持的语句 {type(node).__name__}")


def _rename(expr: str, pid: str, lane: str) -> str:
    """把内联表达式里的保留名 __pid/__lane 换成给定名字。"""
    expr = re.sub(r"\b__pid\b", pid, expr)
    return re.sub(r"\b__lane\b", lane, expr)


def _parse_expr(text: str):
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError as e:
        raise TritonError(f"规约表达式语法错误：{text!r}（{e.msg}）")


def translate_triton(source: str) -> TritonProgram:
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise TritonError(f"内核源码语法错误：第 {e.lineno} 行 {e.msg}")
    kernel = find_kernel(tree)
    spec = parse_spec(ast.get_docstring(kernel))
    params = [a.arg for a in kernel.args.args]
    constexprs = [a.arg for a in kernel.args.args if _is_constexpr(a.annotation)]
    consts = dict(spec["const"])
    for name in constexprs:
        if name not in consts:
            raise TritonError(f"constexpr 参数 {name} 需要用 const: 给出具体值（覆盖性证明需要）")
    pointers = spec["pointers"] or [p for p in params if p.endswith("_ptr")]
    for ptr in spec["size"]:
        if ptr not in pointers:
            raise TritonError(f"size: 指向的不是指针参数 {ptr}")
    scalars = [p for p in params if p not in consts]

    # 初始环境：只有参数和常量，用来翻译 requires / assumes / size
    init = Translator(pointers, consts, {})
    init.setup(params)
    init.spec_mode = True
    sizes = {ptr: init.arith(_parse_expr(text)) for ptr, text in spec["size"].items()}
    requires = [init.boolean(_parse_expr(text)) for text in spec["requires"]]
    assumes = [init.boolean(_parse_expr(text)) for text in spec["assumes"]]

    # 逐 lane 过程
    body = Translator(pointers, consts, sizes)
    body.setup(params)
    for stmt in kernel.body:
        body.stmt(stmt)
    if body.block is None:
        raise TritonError("v1 需要内核用 tl.arange(0, BLOCK) 定义 lane 空间")
    stores = [a for a in body.accesses if a.kind == "store"]
    if len({a.ptr for a in stores}) != len(stores):
        raise TritonError("v1 要求每个指针参数最多写一次")
    body.spec_mode = True
    ensures = [body.boolean(_parse_expr(text)) for text in spec["ensures"]]
    body.spec_mode = False
    frames = [f"!({a.mask}) ==> ({body.mem(a.ptr)}[{a.index}] == {body.old_mem(a.ptr)}[{a.index}])"
              for a in stores if a.mask is not None]

    block = body.block
    decl = ", ".join(f"{p}: int" for p in scalars)
    decl += ", __pid: int, __lane: int, n_programs: int"
    for ptr in pointers:
        decl += f", {body.mem(ptr)}: [int]int, {body.old_mem(ptr)}: [int]int"
    pre = ["0 <= __lane && __lane < " + block, "0 <= __pid && __pid < n_programs"]
    pre += [f"{body.mem(ptr)} == {body.old_mem(ptr)}" for ptr in pointers]
    pre += requires + assumes
    post = ensures + frames
    main = [f"procedure {kernel.name}_lane({decl})"]
    main += [f"  requires {c};" for c in pre]
    main += [f"  ensures {c};" for c in post]
    main.append("{")
    main.append("\n".join("  " + line for line in body.stmts))
    main.append("}")

    procedures = [(f"{kernel.name}_lane", "\n".join(main))]

    # 旁条件：在内联模式下重放一遍，拿到只含参数、__pid、__lane 的下标表达式
    inl = Translator(pointers, consts, sizes, inline=True)
    inl.setup(params)
    for stmt in kernel.body:
        inl.stmt(stmt)
    side_scalars = ", ".join(f"{p}: int" for p in scalars) + ", n_programs: int"
    range1 = f"0 <= __pid1 && __pid1 < n_programs && 0 <= __lane1 && __lane1 < {block}"
    range2 = f"0 <= __pid2 && __pid2 < n_programs && 0 <= __lane2 && __lane2 < {block}"

    for k, a in enumerate([x for x in inl.accesses if x.kind == "store"], 1):
        e1 = _rename(a.index, "__pid1", "__lane1")
        e2 = _rename(a.index, "__pid2", "__lane2")
        lines = [f"procedure {kernel.name}_disjoint_{k}({side_scalars}, __pid1: int, __lane1: int,"
                 " __pid2: int, __lane2: int)",
                 f"  requires {range1};", f"  requires {range2};"]
        lines += [f"  requires {c};" for c in assumes]
        lines.append(f"  ensures (__pid1 != __pid2 || __lane1 != __lane2) ==> ({e1} != {e2});")
        lines.append("{ }")
        procedures.append((f"{kernel.name}_disjoint_{k}", "\n".join(lines)))

        size = sizes.get(a.ptr)
        if size is not None:
            lines = [f"procedure {kernel.name}_cover_{k}({side_scalars}, i: int)",
                     f"  requires 0 <= i && i < {size};"]
            lines += [f"  requires {c};" for c in assumes]
            lines.append(f"  ensures exists __pid: int, __lane: int ::"
                         f" (0 <= __pid && __pid < n_programs && 0 <= __lane && __lane < {block}"
                         f" && {a.index} == {a.ptr} + i);")
            lines.append("{ }")
            procedures.append((f"{kernel.name}_cover_{k}", "\n".join(lines)))

    loads = [x for x in inl.accesses if x.kind == "load"]
    for li, l in enumerate(loads, 1):
        for k, a in enumerate([x for x in inl.accesses if x.kind == "store"], 1):
            if l.ptr != a.ptr:
                continue
            m1 = _rename(l.mask or "true", "__pid1", "__lane1")
            m2 = _rename(a.mask or "true", "__pid2", "__lane2")
            e1 = _rename(l.index, "__pid1", "__lane1")
            e2 = _rename(a.index, "__pid2", "__lane2")
            lines = [f"procedure {kernel.name}_indep_{li}_{k}({side_scalars}, __pid1: int, __lane1: int,"
                     " __pid2: int, __lane2: int)",
                     f"  requires {range1};", f"  requires {range2};"]
            lines += [f"  requires {c};" for c in assumes]
            lines.append(f"  ensures (({m1}) && ({m2}) && (__pid1 != __pid2 || __lane1 != __lane2))"
                         f" ==> ({e1} != {e2});")
            lines.append("{ }")
            procedures.append((f"{kernel.name}_indep_{li}_{k}", "\n".join(lines)))

    notes = [
        "不同指针参数指向互不重叠的内存：未验证，作为启动假设。",
        f"lane 长度取具体值 {block}；覆盖性是在这个块大小下证明的。",
        "Triton 编译器与本前端的语义模型之间是独立信任边界：这里验证的是模型，不是编译后的 PTX。",
    ]
    for ptr in pointers:
        if ptr not in sizes:
            notes.append(f"指针 {ptr} 没有声明 size:，其访存越界检查被跳过。")
    return TritonProgram(kernel.name, procedures, notes, spec)


def verify_triton(source: str, timeout_ms: int = 10000, lock: str = None):
    """翻译并验证一个 Triton 内核，返回 (合并后的 Report, TritonProgram)。

    lock 给出时先核对规约 hash，不一致直接抛 SpecLockError。
    """
    program = translate_triton(source)
    spec_version = triton_spec_hash(program.spec)
    if lock is not None and lock != spec_version:
        raise SpecLockError(f"规约已被修改：lock 记录 {lock}，当前 {spec_version}")
    results = []
    for name, bpl in program.procedures:
        report = verify_source(bpl, timeout_ms)
        for r in report.results:
            r.vc = VC(r.vc.kind, f"[{name}] {r.vc.description}", r.vc.formula, r.vc.line)
            results.append(r)
    return Report(results, spec_version, source_hash(source),
                  spec_locked=lock is not None,
                  spec_matches_lock=True if lock is not None else None), program
