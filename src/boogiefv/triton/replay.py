"""失败定位：把反例代入逐 lane 过程的执行轨迹具体算一遍，找出第一条不成立的断言。"""

from fractions import Fraction
from ..ast_nodes import (And, BinOp, BitsEq, BoolLit, Cmp, FloatLit, FloatPred, Imp, Ite, Not, Num, Or,
                         Select, Var)
from ..boogie_parser import BoogieParser
from ..parser import ParseError
from ..solver import parse_array_model
from .f32 import _f32, _fadd, _fdiv, _fmul, _is_inf, _is_nan, _parse_f32_text


def _array_model(model, conv=int):
    """把反例里的数组模型整理成 (默认值, {下标: 值})；认不出来的返回 None。

    反例里的数组是 solver 给出的结构化字典 {"else": 默认值, "下标": 值, ...}；
    嵌套 map 等认不出来的形式是截断的文本，按未知处理。conv 把元素值换成 Python 值。
    """
    if model is None:           # 反例里没有这张图（比如旁条件过程里根本没有它）
        return None
    try:
        if isinstance(model, dict):
            if "else" not in model:
                return None
            entries = {int(k): conv(v) for k, v in model.items() if k != "else"}
            return conv(model["else"]), entries
        return parse_array_model(model, conv)
    except (ValueError, TypeError):
        return None


def _value(e, env: dict):
    """在反例赋值下求算术表达式的值；认不出来的 map 读取返回 None。

    int 表达式的值是 Python int；f32 表达式的值是 Fraction（有限值）、math.inf 或 NaN。
    """
    if isinstance(e, Num):
        return e.value
    if isinstance(e, FloatLit):
        try:
            return _f32(Fraction(e.text))
        except (ValueError, ZeroDivisionError):
            return None
    if isinstance(e, Var):
        v = env.get(e.name)
        return v if isinstance(v, (int, Fraction, float)) and not isinstance(v, bool) else None
    if isinstance(e, Select):
        if not isinstance(e.map, Var):
            return None
        conv = _parse_f32_text if e.map.name.startswith("memf") else int
        model = _array_model(env.get(e.map.name), conv)
        index = _value(e.index, env)
        if model is None or index is None:
            return None
        default, entries = model
        return entries.get(index, default)
    if isinstance(e, Ite):        # // 与 % 展开成的 ite(…)，常量表达式求值时要能算
        cond = _truth(e.cond, env)
        if cond is None:
            return None
        return _value(e.then if cond else e.else_, env)
    if isinstance(e, BinOp):
        a, b = _value(e.left, env), _value(e.right, env)
        if a is None or b is None:
            return None
        if isinstance(a, float) or isinstance(b, float) or isinstance(a, Fraction) or isinstance(b, Fraction):
            if e.op == "+":
                return _fadd(a, b)
            if e.op == "-":
                return _fadd(a, -b)
            if e.op == "*":
                return _fmul(a, b)
            if e.op == "/":
                return _fdiv(a, b)
            return None
        if e.op == "+":
            return a + b
        if e.op == "-":
            return a - b
        if e.op == "*":
            return a * b
        if e.op == "div":
            return a // b
        if e.op == "mod":
            return a % b
    return None


def _truth(b, env: dict):
    """三值求值：True / False / None（未知）。量词一律未知。"""
    if isinstance(b, BoolLit):
        return b.value
    if isinstance(b, Cmp):
        a, c = _value(b.left, env), _value(b.right, env)
        if a is None or c is None:
            return None
        # Python 对 NaN 的比较与 IEEE 一致：< <= > >= == 为假，!= 为真
        return {"<": a < c, "<=": a <= c, ">": a > c, ">=": a >= c,
                "==": a == c, "!=": a != c}[b.op]
    if isinstance(b, FloatPred):
        v = _value(b.expr, env)
        if v is None:
            return None
        if b.kind == "isnan":
            return _is_nan(v)
        if b.kind == "isinf":
            return _is_inf(v)
        return not _is_nan(v) and not _is_inf(v)
    if isinstance(b, BitsEq):
        a, c = _value(b.left, env), _value(b.right, env)
        if a is None or c is None:
            return None
        return a == c or (_is_nan(a) and _is_nan(c))
    if isinstance(b, Not):
        v = _truth(b.operand, env)
        return None if v is None else not v
    if isinstance(b, (And, Or, Imp)):
        left, right = _truth(b.left, env), _truth(b.right, env)
        if left is None or right is None:
            return None
        if isinstance(b, And):
            return left and right
        if isinstance(b, Or):
            return left or right
        return (not left) or right
    return None


def _eval_int(text: str, env: dict):
    try:
        return _value(BoogieParser(text).parse_aexpr(), env)
    except ParseError:
        return None


def _eval_bool(text: str, env: dict):
    try:
        return _truth(BoogieParser(text).parse_bexpr(), env)
    except ParseError:
        return None


def _failed_assert(trace, env: dict):
    """按反例把逐 lane 过程具体执行一遍（只算标量），返回第一条不成立的访存断言。

    反例里只有 VC 的自由变量，程序变量在 wp 里被代换掉了，所以要顺着轨迹重新算出来。
    数组模型取反例里的结构化值（见 _array_model），认不出来的地址算不出值，
    该断言视为未知，不定位。
    """
    assigned = set()

    def run(steps, env):
        for step in steps:
            if step[0] == "assign":
                _, name, text, kind = step
                value = _eval_bool(text, env) if kind == "flag" else _eval_int(text, env)
                env[name] = None if value is None else (int(value) if kind == "flag" else value)
                assigned.add(name)
            elif step[0] == "if":
                cond = _eval_bool(step[1], env)
                if cond is None:
                    for name in assigned:
                        env[name] = None
                else:
                    found = run(step[2] if cond else step[3], env)
                    if found:
                        return found      # 分支里不成立的断言也要报出来
            elif step[0] == "loop":
                _, var, hi, step_text, body = step
                count = 0
                while count < 10000 and _eval_bool(f"{var} < {hi}", env) is True:
                    found = run(body, env)
                    if found:
                        return found
                    current = env.get(var)
                    if not isinstance(current, int):
                        break
                    env[var] = current + int(step_text)
                    count += 1
            elif step[0] == "while":
                # 普通 while 循环：("while", 条件文本, 步进语句或 None, 循环体轨迹)
                _, cond_text, incr, body = step
                count = 0
                while count < 10000 and _eval_bool(cond_text, env) is True:
                    found = run(body, env)
                    if found:
                        return found
                    if incr is not None:
                        run([incr], env)
                    count += 1
            elif step[0] == "store":
                # 写入 int 内存图：重放要读到本 lane 写过的值（f32 图的值认不出来，不更新）
                _, mem, index_text, value_text = step
                if not mem.startswith("memf"):
                    model = _array_model(env.get(mem))
                    index, value = _eval_int(index_text, env), _eval_int(value_text, env)
                    if model is not None and index is not None and value is not None:
                        default, entries = model
                        entries[index] = value
                        env[mem] = {"else": default, **entries}
            elif step[0] == "assert" and _eval_bool(step[2], env) is False:
                return step[1], step[3]
        return None

    return run(trace, dict(env))
