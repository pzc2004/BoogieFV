"""f32 辅助：Python 浮点常量写成 Boogie++ 字面量；具体单精度算术在 boogiefv.f32 里。"""

import math
import struct

from ..f32 import (_f32, _fadd, _fdiv, _fmul, _is_inf, _is_nan,  # noqa: F401  反例重放从这里导入
                   _parse_f32_text)
from .model import TritonError


def _float_text(value: float) -> str:
    """Python 浮点常量在 Boogie++ 里的写法：先取成 f32，再写出能还原它的最短十进制。"""
    if math.isnan(value) or math.isinf(value):
        raise TritonError("不支持 inf / nan 字面量")
    try:
        return repr(struct.unpack("<f", struct.pack("<f", value))[0])
    except OverflowError:
        raise TritonError(f"浮点字面量 {value!r} 超出 f32 的范围")
