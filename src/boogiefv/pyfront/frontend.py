"""普通 Python 子集前端：把带类型标注的 Python 函数翻译成 Boogie++ 过程并验证。

支持的子集（其余一律拒绝）：

- 顶层 `def`（最后一个是入口），参数和返回值要有类型标注：`int`、`bool`、`list[int]`（或 `-> None`）；
- 语句：赋值、增量赋值、`if` / `elif` / `else`、`while`、`for k in range(...)`、`return`（只能在末尾）、
  `assert`、`pass`、`a.append(v)`、调用没有返回值的函数；
- 表达式：整数与布尔字面量、`+ - * // %`（除数是正整数常量）、一元负号、比较、`and` / `or` / `not`、
  `len(a)`、`a[i]`、函数调用；
- 规约写在 docstring 里：`requires:` / `ensures:`（`result` 是返回值，`old(e)` 是入口时的值）/
  `invariant:` / `overflow: int32`；规约里可以用 `all(...)` / `any(...)` 有界量词和 `sum(a, lo, hi)`。

值的模型：`int` / `bool` 是标量；`list[int]` 是一张整数 map 加一个长度变量 `a__len`，按值传递，没有别名。
"""

import ast

from ..parser import ParseError
from ..speclock import SpecLockError, source_hash, triton_spec_hash
from ..triton.model import SUM_DECLS
from ..triton.replay import _failed_assert
from ..triton.syntax import _render
from ..vcgen import VC
from ..verify import Report, verify_source
from .model import FunctionInfo, PythonError, PythonProgram
from .syntax import annotation_type, check_returns, find_functions, is_docstring, parse_spec
from .translator import FunctionTranslator

FAILED_LABELS = {"下标越界": ("assert", "列表下标越界"),
                 "断言": ("assert", "assert 不成立"),
                 "溢出": ("overflow", "算术结果可能超出机器整数范围")}


def _function_info(node) -> FunctionInfo:
    if node.decorator_list:
        raise PythonError(f"函数 {node.name} 不支持装饰器")
    if node.args.vararg or node.args.kwarg or node.args.kwonlyargs:
        raise PythonError(f"函数 {node.name} 不支持 *args / **kwargs / 仅关键字参数")
    params = []
    defaults = node.args.defaults            # 对应最后 len(defaults) 个位置参数
    with_default = {a.arg for a in node.args.args[len(node.args.args) - len(defaults):]}
    for arg in node.args.args:
        ty = annotation_type(arg.annotation)
        if ty is None:
            raise PythonError(f"函数 {node.name} 的参数 {arg.arg} 需要类型标注（int、bool 或 list[int]）")
        if arg.arg in with_default:
            raise PythonError(f"函数 {node.name} 的参数 {arg.arg} 不支持默认值")
        params.append((arg.arg, ty))
    if node.returns is None or (isinstance(node.returns, ast.Constant) and node.returns.value is None):
        ret = None
    else:
        ret = annotation_type(node.returns)
        if ret not in ("int", "bool"):
            raise PythonError(f"函数 {node.name} 的返回类型只支持 int、bool 或 None")
    body = list(node.body)
    if body and is_docstring(body[0]):
        body = body[1:]
    spec = parse_spec(ast.get_docstring(node))
    if spec["overflow"] is not None and spec["overflow"] not in ("int32", "int64"):
        raise PythonError(f"overflow: 只支持 int32 / int64，遇到 {spec['overflow']!r}")
    check_returns(body, ret)
    return FunctionInfo(node.name, params, ret, spec, body)


def _procedure_text(info: FunctionInfo, translator: FunctionTranslator, ensures: list):
    """过程头、规约与过程体；返回 (Boogie++ 文本, 生成行号 -> Python 行号)。"""
    params = []
    for name, ty in info.params:
        if ty == "list":
            params += [f"{name}: [int]int", f"{name}__len: int"]
        else:
            params.append(f"{name}: {ty}")
    returns = "" if info.ret is None else f" returns (result: {info.ret})"
    main = [f"procedure {info.name}({', '.join(params)}){returns}"]
    main += [f"  requires {c};" for c in translator.requires_texts]
    main += [f"  ensures {c};" for c in ensures]
    main.append("{")
    body_text, body_lines = _render(translator.stmts)
    main.append(body_text)
    main.append("}")
    # main 此时是 [过程头, 规约…, "{", 函数体, "}"]，函数体第一行的行号是 len(main) - 1
    line_map = {n + len(main) - 2: src for n, src in body_lines.items()}
    return "\n".join(main), line_map


def translate_python(source: str) -> PythonProgram:
    """翻译一个 Python 源文件：每个顶层函数一条 Boogie++ 过程，最后一个函数是入口。"""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise PythonError(f"源码语法错误：第 {e.lineno} 行 {e.msg}")
    functions = find_functions(tree)
    if not functions:
        raise PythonError("需要至少一个顶层 def 函数")
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.Expr, ast.Import, ast.ImportFrom)):
            raise PythonError(f"模块层只支持 def 和 import，遇到 {type(node).__name__}"
                              "（模块级变量请作为函数参数传入）")
    infos = {node.name: _function_info(node) for node in functions}
    procedures, lines, traces, overflows, spec = [], {}, {}, {}, {}
    used_sums = False
    for node in functions:
        info = infos[node.name]
        translator = FunctionTranslator(info, infos)
        # 列表长度是自然数：每个列表参数自动带上 a__len >= 0
        lengths = [f"{name}__len >= 0" for name, ty in info.params if ty == "list"]
        translator.requires_texts = lengths + [translator.spec(text) for text in info.spec["requires"]]
        for stmt in info.body:
            translator.stmt(stmt)
        ensures = [translator.spec(text) for text in info.spec["ensures"]]
        text, line_map = _procedure_text(info, translator, ensures)
        procedures.append((info.name, text))
        lines[info.name] = line_map
        traces[info.name] = translator.trace
        overflows[info.name] = info.spec["overflow"]
        spec[info.name] = info.spec
        used_sums = used_sums or translator.used_sums
    if used_sums:
        # 规约里的 sum(a, lo, hi) 用未解释函数 __sumi，要声明在最前面
        decls = SUM_DECLS["int"]
        first = procedures[0][0]
        procedures[0] = (first, decls + procedures[0][1])
        shift = decls.count("\n") + 1
        lines[first] = {n + shift: src for n, src in lines[first].items()}
    notes = [
        "规约（requires / ensures / invariant）由人确认；old(e) 指函数入口时的值。",
        "列表长度是自然数：每个列表参数自动带上 a__len >= 0，不需要写在 requires 里。",
        "list[int] 按值传递：函数调用不会修改调用方的列表，b = a 这样的别名不支持。",
        "不写 decreases 的循环只验证部分正确性：不证明终止。",
        "没有建模：浮点、异常、类、闭包、生成器、推导式。",
    ]
    signature = {"functions": {name: {"params": [[n, ty] for n, ty in info.params],
                                        "returns": info.ret}
                                 for name, info in infos.items()},
                 "entry": functions[-1].name}
    return PythonProgram(functions[-1].name, procedures, notes, spec, lines, traces, overflows,
                         signature)


def verify_python(source: str, timeout_ms: int = 10000, lock: str = None):
    """翻译并验证一个 Python 源文件，返回 (Report, PythonProgram)。

    lock 给出时先核对规约 hash，不一致直接抛 SpecLockError。
    整个文件作为一条 Boogie++ 程序验证（函数之间按契约调用），行号再换回 Python 源码。
    """
    program = translate_python(source)
    spec_version = triton_spec_hash(program.spec, program.signature)
    if lock is not None and lock != spec_version:
        raise SpecLockError(f"规约已被修改：lock 记录 {lock}，当前 {spec_version}")
    text, starts = "", {}
    for name, bpl in program.procedures:
        starts[name] = text.count("\n") + 1      # 这一段第一行在整段文本里的行号（从 1 起）
        text += bpl + "\n\n"
    try:
        report = verify_source(text, timeout_ms)
    except ParseError as e:
        raise PythonError(f"生成的 Boogie++ 程序不合法：{e}")
    named = len(program.procedures) > 1           # 多于一个过程时 Boogie++ 会在描述前加 [过程名]
    results = []
    warnings = []
    for w in report.warnings:
        name = next((n for n, start in starts.items() if w["line"] >= start), program.name)
        mapping = program.lines.get(name, {})
        warnings.append({"kind": w["kind"], "description": w["description"],
                         "line": mapping.get(w["line"] - starts[name] + 1, 0)})
    for r in report.results:
        name = next((n for n, start in starts.items() if r.vc.line >= start), program.name)
        mapping = program.lines.get(name, {})
        kind, desc = r.vc.kind, r.vc.description
        line = mapping.get(r.vc.line - starts[name] + 1, 0)
        if r.status == "invalid" and r.vc.kind == "entry":
            # 把反例代入执行轨迹，定位到具体哪条断言不成立
            failed = _failed_assert(program.traces.get(name, []), r.counterexample)
            if failed:
                label, src = failed
                kind, message = FAILED_LABELS[label]
                desc = f"[{name}] {message}" if named else message
                line = src
        r.vc = VC(kind, desc, r.vc.formula, line)
        results.append(r)
    return Report(results, spec_version, source_hash(source),
                  spec_locked=lock is not None,
                  spec_matches_lock=True if lock is not None else None, warnings=warnings), program
