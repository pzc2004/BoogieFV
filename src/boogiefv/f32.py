"""f32 的具体算术：反例重放（triton/replay.py）与具体执行（interp.py）共用。

有限值用 Fraction 精确表示，无穷用 math.inf，NaN 用 float("nan")，所以每一步运算都是
"精确结果再就近舍入到 f32"，不会经过 Python float 的二次舍入。
"""
import math
from fractions import Fraction


def _is_nan(x) -> bool:
    return isinstance(x, float) and x != x


def _is_inf(x) -> bool:
    return isinstance(x, float) and math.isinf(x)


def _f32(x: Fraction):
    """把有理数按就近舍入（ties-to-even）取成 f32 的精确值；超出范围返回无穷。"""
    if x == 0:
        return Fraction(0)
    sign = -1 if x < 0 else 1
    x = abs(x)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2) ** e:
        e -= 1
    elif x >= Fraction(2) ** (e + 1):
        e += 1
    quantum = Fraction(1, 1 << 149) if e < -126 else Fraction(2) ** (e - 23)
    result = round(x / quantum) * quantum      # round 对 Fraction 是 ties-to-even
    if result >= Fraction(2) ** 128:
        return math.inf if sign > 0 else -math.inf
    return sign * result


def _parse_f32_text(text):
    """反例里 f32 值的文本（见 solver.float_text）还原成 Fraction / 无穷 / NaN。"""
    if text in ("NaN", "nan"):
        return float("nan")
    if text in ("inf", "+inf", "-inf"):
        return math.inf if not text.startswith("-") else -math.inf
    return Fraction(float(text))


def _fadd(a, b):
    if _is_nan(a) or _is_nan(b):
        return float("nan")
    if _is_inf(a) and _is_inf(b):
        return float("nan") if (a > 0) != (b > 0) else a
    if _is_inf(a):
        return a
    if _is_inf(b):
        return b
    return _f32(a + b)


def _fmul(a, b):
    if _is_nan(a) or _is_nan(b) or (_is_inf(a) and b == 0) or (_is_inf(b) and a == 0):
        return float("nan")
    sign = -math.inf if (a < 0) != (b < 0) else math.inf
    if _is_inf(a) or _is_inf(b):
        return sign
    return _f32(a * b)


def _fdiv(a, b):
    if _is_nan(a) or _is_nan(b) or (_is_inf(a) and _is_inf(b)) or (a == 0 and b == 0):
        return float("nan")
    sign = -math.inf if (a < 0) != (b < 0) else math.inf
    if _is_inf(a) or b == 0:
        return sign
    if _is_inf(b):
        return Fraction(0)
    return _f32(a / b)
