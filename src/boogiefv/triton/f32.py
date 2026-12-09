"""f32 辅助：Python 浮点常量写成 Boogie++ 字面量；反例重放用的精确单精度算术。"""

import math
import struct
from fractions import Fraction
from .model import TritonError


def _float_text(value: float) -> str:
    """Python 浮点常量在 Boogie++ 里的写法：先取成 f32，再写出能还原它的最短十进制。"""
    if math.isnan(value) or math.isinf(value):
        raise TritonError("不支持 inf / nan 字面量")
    try:
        return repr(struct.unpack("<f", struct.pack("<f", value))[0])
    except OverflowError:
        raise TritonError(f"浮点字面量 {value!r} 超出 f32 的范围")


# ---- 反例重放用的 f32 算术：有限值用 Fraction 精确表示，无穷用 math.inf，NaN 用 float("nan") ----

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
