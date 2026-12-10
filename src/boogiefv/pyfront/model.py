"""Python 子集前端的数据模型。"""

from dataclasses import dataclass, field


class PythonError(Exception):
    pass


@dataclass
class FunctionInfo:
    """一个顶层函数：名字、参数类型、返回类型、docstring 里的规约。"""
    name: str
    params: list            # [(参数名, "int" | "bool" | "list")]
    ret: str                # "int" | "bool" | None（没有返回值）
    spec: dict              # requires / ensures / invariant / overflow
    body: list = field(default_factory=list)   # 去掉 docstring 之后的函数体


@dataclass
class PythonProgram:
    name: str
    procedures: list = field(default_factory=list)   # [(过程名, Boogie++ 源码)]
    notes: list = field(default_factory=list)        # 信任边界与未验证项
    spec: dict = field(default_factory=dict)         # 各函数的 docstring 规约
    lines: dict = field(default_factory=dict)        # 过程名 -> {生成代码行号: Python 源码行号}
    traces: dict = field(default_factory=dict)       # 过程名 -> 执行轨迹
    overflows: dict = field(default_factory=dict)    # 过程名 -> 溢出检查宽度
    signature: dict = field(default_factory=dict)    # {functions: {名: {params, returns}}, entry}
