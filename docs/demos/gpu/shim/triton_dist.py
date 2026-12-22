# triton_dist 的替身：rank() / num_ranks() / symm_at()。
"""triton_dist 的替身：rank() / num_ranks() / symm_at()，对称缓冲区是一整块 arena。

Triton 在跟踪时把 (rank + 1) % num_ranks 算成张量，symm_at 用 builtin 接住 _builder，
再按 rank 选别的 rank 的 arena 基址（where）。
"""
import os

import triton.language as tl
from triton.language import semantic
from triton.language.core import _to_tensor, builtin, tensor

_ARENAS, _RANK = [0, 0, 0, 0], int(os.environ.get("RANK", "0"))


def set_arenas(bases, rank):
    global _ARENAS, _RANK
    _ARENAS, _RANK = list(bases), rank


def rank():
    return _RANK


def num_ranks():
    return int(os.environ["WORLD_SIZE"])


@builtin
def symm_at(ptr, r, _builder=None):
    T = lambda x: x if isinstance(x, tensor) else _to_tensor(x, _builder)
    off = semantic.sub(semantic.cast(ptr, tl.int64, _builder), T(_ARENAS[_RANK]), _builder)
    addr = None
    for j, base in enumerate(_ARENAS):
        cand = semantic.add(off, T(base), _builder)
        addr = cand if addr is None else semantic.where(semantic.equal(T(r), T(j), _builder), cand, addr, _builder)
    return semantic.cast(addr, ptr.dtype, _builder)
