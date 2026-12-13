"""规约锁定：只对对外规约算 hash，并把人工确认过的 hash 记到 lock 文件里。

规约 = 前条件 + 后条件 + 参数签名 + 人工确认的假设
（Boogie++ 里是 `assume` 语句；Triton / Python 里是 docstring 的规约行）。
实现和内部循环不变式不参与 hash，所以 agent 改实现或调不变式不会触发规约变更，
改规约、改签名或新增 `assume` 一定会触发。
"""
import hashlib
import json
import pathlib
from dataclasses import fields, is_dataclass

from .ast_nodes import Assume, Program


class SpecLockError(Exception):
    pass


def canonical(node) -> str:
    """与格式无关的规范序列化：忽略行号，字段按声明顺序，字典按键排序。"""
    if is_dataclass(node) and not isinstance(node, type):
        parts = []
        for f in fields(node):
            if f.name == "line":
                continue
            parts.append(f"{f.name}={canonical(getattr(node, f.name))}")
        return f"{type(node).__name__}({','.join(parts)})"
    if isinstance(node, (list, tuple)):
        return "[" + ",".join(canonical(x) for x in node) + "]"
    if isinstance(node, dict):
        return "{" + ",".join(f"{k}:{canonical(node[k])}" for k in sorted(node)) + "}"
    return repr(node)


def collect_assumes(stmts) -> list:
    out = []
    for stmt in stmts:
        if isinstance(stmt, Assume):
            out.append(stmt.cond)
        elif hasattr(stmt, "then_body"):
            out += collect_assumes(stmt.then_body + stmt.else_body)
        elif hasattr(stmt, "body"):
            out += collect_assumes(stmt.body)
    return out


def boogie_spec_hash(program: Program) -> str:
    """对外规约：全局变量、未解释函数与公理、每个过程的签名、requires / ensures / modifies，
    以及过程体里的 assume。"""
    payload = canonical({
        "globals": program.globals,
        "functions": program.functions,
        "axioms": program.axioms,
        "procedures": [{
            "name": p.name,
            "params": p.params,
            "returns": p.returns,
            "requires": p.requires,
            "ensures": p.ensures,
            "modifies": p.modifies,
            "assumes": collect_assumes(p.body),
        } for p in program.procedures],
    })
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _squeeze(value):
    """压缩空白：docstring 规约改排版不算改规约。"""
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, (list, tuple)):
        return [_squeeze(v) for v in value]
    if isinstance(value, dict):
        return {k: _squeeze(v) for k, v in value.items()}
    return value


HINT_KEYS = ("invariant", "decreases")


def _without_hints(value):
    """去掉 invariant / decreases：循环不变式和终止度量是证明提示，不是对外契约，不进规约 hash。"""
    if isinstance(value, dict):
        return {k: _without_hints(v) for k, v in value.items() if k not in HINT_KEYS}
    if isinstance(value, (list, tuple)):
        return [_without_hints(v) for v in value]
    return value


def triton_spec_hash(spec: dict, signature) -> str:
    """Triton / Python 前端的规约 hash：docstring 里的对外规约行 + 参数签名。

    spec 是 docstring 解析出来的规约字典，signature 是参数签名（参数名、种类或类型、
    返回类型）。循环不变式（invariant）和终止度量（decreases）不参与：它们是证明提示，
    不是对外契约。
    """
    payload = {"spec": _without_hints(_squeeze(spec)), "signature": _squeeze(signature)}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def lock_path(source: pathlib.Path) -> pathlib.Path:
    return source.with_suffix(source.suffix + ".lock.json")


def write_lock(source: pathlib.Path, spec_version: str, note: str = "") -> pathlib.Path:
    path = lock_path(source)
    data = {"source": source.name, "spec_version": spec_version, "note": note}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def read_lock(source: pathlib.Path):
    path = lock_path(source)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
