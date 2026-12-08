"""规约锁定：只对对外规约算 hash，并把人工确认过的 hash 记到 lock 文件里。

规约 = 前条件 + 后条件 + 参数签名 + 人工确认的假设
（Boogie++ 里是 `assume` 语句；Triton 里是 docstring 的
requires / ensures / assumes / size / const / pointers）。
实现和内部循环不变式不参与 hash，所以 agent 改实现不会触发规约变更，
改规约或新增 `assume` 一定会触发。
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
    payload = canonical({
        "pre": program.pre,
        "post": program.post,
        "assumes": collect_assumes(program.body),
        "signature": program.signature,
    })
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def triton_spec_hash(spec: dict) -> str:
    """Triton 规约来自 docstring：压缩空白后序列化，改排版不算改规约。"""
    normalized = {}
    for key, value in spec.items():
        if isinstance(value, list):
            normalized[key] = [" ".join(x.split()) for x in value]
        elif isinstance(value, dict):
            normalized[key] = {k: (" ".join(v.split()) if isinstance(v, str) else v)
                               for k, v in value.items()}
        else:
            normalized[key] = value
    payload = json.dumps(normalized, sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
