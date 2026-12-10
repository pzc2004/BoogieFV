"""命令行入口：python -m boogiefv [lock] [--json] [--triton] [--overflow [int32|int64|f32]] <文件> [超时毫秒]

退出码：0 = PASS，1 = FAIL（有反例），2 = UNKNOWN 或输入错误，3 = 规约锁定被破坏。
--json 时输出结构化验证报告，否则输出人类可读文本。
--triton 时把输入当作 @triton.jit 内核，先翻译成 Boogie++ 再验证。
--python 时把输入当作普通 Python 函数（带类型标注，规约写在 docstring 里）。
--overflow 时对 Triton 内核打开 int32 溢出检查；--overflow f32 检查浮点运算的结果是否有限
（内核 docstring 里写 overflow: int32 / overflow: f32 也一样）。
lock 子命令把当前规约的 hash 写入 <文件>.lock.json，供后续验证核对。
"""
import json
import pathlib
import sys

from .boogie_parser import parse_boogie
from .parser import ParseError
from .pyfront import PythonError, translate_python, verify_python
from .speclock import (SpecLockError, boogie_spec_hash, read_lock,
                       triton_spec_hash, write_lock)
from .triton import TritonError, translate_triton, verify_triton
from .verify import format_report, verify_source


def lock_main(argv):
    triton_mode = "--triton" in argv
    python_mode = "--python" in argv
    argv = [arg for arg in argv if arg not in ("--triton", "--python")]
    if len(argv) != 1:
        print("用法: python -m boogiefv lock [--triton | --python] <文件>")
        return 2
    path = pathlib.Path(argv[0])
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"读取文件失败: {e}")
        return 2
    try:
        if triton_mode:
            program = translate_triton(text)
            spec = triton_spec_hash(program.spec, program.signature)
        elif python_mode:
            program = translate_python(text)
            spec = triton_spec_hash(program.spec, program.signature)
        else:
            spec = boogie_spec_hash(parse_boogie(text))
    except (ParseError, TritonError, PythonError) as e:
        print(f"解析失败: {e}")
        return 2
    out = write_lock(path, spec, note="人工确认规约后锁定")
    print(f"已锁定规约 {spec}")
    print(f"lock 文件: {out}")
    return 0


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    if argv and argv[0] == "lock":
        return lock_main(argv[1:])
    json_mode = "--json" in argv
    triton_mode = "--triton" in argv
    python_mode = "--python" in argv
    overflow_mode = "--overflow" in argv
    if overflow_mode:
        index = argv.index("--overflow")
        if index + 1 < len(argv) and argv[index + 1] in ("int32", "int64", "f32"):
            overflow_mode = argv.pop(index + 1)   # --overflow f32：检查浮点运算结果是否有限
    argv = [arg for arg in argv if arg not in ("--json", "--triton", "--python", "--overflow")]
    if len(argv) < 1:
        print(__doc__)
        return 2
    path = pathlib.Path(argv[0])
    timeout_ms = int(argv[1]) if len(argv) > 1 else 10000
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"读取文件失败: {e}")
        return 2
    lock_data = read_lock(path)
    lock = lock_data["spec_version"] if lock_data else None
    program = None
    try:
        if triton_mode:
            report, program = verify_triton(text, timeout_ms, lock=lock, overflow=overflow_mode)
        elif python_mode:
            report, program = verify_python(text, timeout_ms, lock=lock)
        else:
            report = verify_source(text, timeout_ms, lock=lock)
    except SpecLockError as e:
        print(f"规约锁定被破坏: {e}")
        print("规约只能由人修改；请人工复核后重新 lock。")
        return 3
    except (ParseError, TritonError, PythonError) as e:
        print(f"解析失败: {e}")
        return 2
    if json_mode:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(format_report(report))
        if program is not None:
            for note in program.notes:
                print(f"备注: {note}")
    return {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}[report.status]


if __name__ == "__main__":
    sys.exit(main())
