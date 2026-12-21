"""命令行入口：python -m boogiefv [lock] [--json] [--triton] [--overflow [int32|int64|f32]] <文件> [超时毫秒]

退出码：0 = PASS，1 = FAIL（有反例），2 = UNKNOWN 或输入错误，3 = 规约锁定被破坏。
--json 时在标准输出打印一个 JSON 对象（验证报告、lock 结果或错误），否则输出人类可读文本。
--triton 时把输入当作 @triton.jit 内核，先翻译成 Boogie++ 再验证。
--python 时把输入当作普通 Python 函数（带类型标注，规约写在 docstring 里）。
--overflow 时对 Triton 内核打开 int32 溢出检查；--overflow f32 检查浮点运算的结果是否有限
（内核 docstring 里写 overflow: int32 / overflow: f32 也一样）。
--expect <规约 hash> 核对规约与给定的 hash 是否一致（不一致退出码 3），不读旁边的锁文件：
调用方自己保管"锁住的是哪个版本"时用它。
lock 子命令把当前规约的 hash 写入 <文件>.lock.json，供后续验证核对（lock 出现在参数里任意位置都算子命令）。

JSON 协议（给 agent 闭环、CI 之类的调用方用）：
  验证  {"status": "PASS" | "FAIL" | "UNKNOWN", "spec_version", "source_version",
         "spec_locked", "spec_matches_lock", "results": [...], "notes": [...]}
  锁定  {"status": "LOCKED", "spec_version", "lock_file"}
  出错  {"status": "ERROR", "kind": "usage" | "io" | "parse" | "spec_lock" | "internal", "error"}
出错时标准输出只有这个 JSON 对象，退出码是 2（规约锁定被破坏是 3）。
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

PARSE_ERRORS = (ParseError, TritonError, PythonError, SyntaxError)


def _print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _fail(json_mode, kind, message, code, human=None):
    """出错：--json 时只打印结构化错误，否则打印给人看的文字。"""
    if json_mode:
        _print_json({"status": "ERROR", "kind": kind, "error": message})
    else:
        for line in human or [message]:
            print(line)
    return code


def lock_main(argv):
    json_mode = "--json" in argv
    triton_mode = "--triton" in argv
    python_mode = "--python" in argv
    argv = [arg for arg in argv if arg not in ("--triton", "--python", "--json")]
    usage = "用法: python -m boogiefv lock [--json] [--triton | --python] <文件>"
    if len(argv) != 1:
        return _fail(json_mode, "usage", usage, 2)
    path = pathlib.Path(argv[0])
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        return _fail(json_mode, "io", f"读取文件失败: {e}", 2)
    try:
        if triton_mode:
            program = translate_triton(text)
            spec = triton_spec_hash(program.spec, program.signature)
        elif python_mode:
            program = translate_python(text)
            spec = triton_spec_hash(program.spec, program.signature)
        else:
            spec = boogie_spec_hash(parse_boogie(text))
    except PARSE_ERRORS as e:
        return _fail(json_mode, "parse", f"解析失败: {e}", 2)
    except Exception as e:   # 内部错误：不能当作通过
        if not json_mode:
            raise
        return _fail(json_mode, "internal", f"{type(e).__name__}: {e}", 2)
    out = write_lock(path, spec, note="人工确认规约后锁定")
    if json_mode:
        _print_json({"status": "LOCKED", "spec_version": spec, "lock_file": str(out)})
    else:
        print(f"已锁定规约 {spec}")
        print(f"lock 文件: {out}")
    return 0


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    if "lock" in argv:   # 子命令：lock 出现在参数里任意位置都算
        return lock_main([arg for arg in argv if arg != "lock"])
    json_mode = "--json" in argv
    triton_mode = "--triton" in argv
    python_mode = "--python" in argv
    overflow_mode = "--overflow" in argv
    if overflow_mode:
        index = argv.index("--overflow")
        if index + 1 < len(argv) and argv[index + 1] in ("int32", "int64", "f32"):
            overflow_mode = argv.pop(index + 1)   # --overflow f32：检查浮点运算结果是否有限
    expect = None
    if "--expect" in argv:
        index = argv.index("--expect")
        if index + 1 >= len(argv):
            return _fail(json_mode, "usage", "--expect 后面要跟规约的 hash", 2)
        expect = argv[index + 1]
        del argv[index:index + 2]
    argv = [arg for arg in argv if arg not in ("--json", "--triton", "--python", "--overflow")]
    if len(argv) < 1:
        if json_mode:
            return _fail(json_mode, "usage", "用法: python -m boogiefv [--json] [--triton | --python] <文件> [超时毫秒]", 2)
        print(__doc__)
        return 2
    path = pathlib.Path(argv[0])
    try:
        timeout_ms = int(argv[1]) if len(argv) > 1 else 10000
    except ValueError:
        return _fail(json_mode, "usage", f"超时毫秒必须是整数，遇到 {argv[1]!r}", 2)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        return _fail(json_mode, "io", f"读取文件失败: {e}", 2)
    lock_data = read_lock(path)
    lock = expect if expect is not None else (lock_data["spec_version"] if lock_data else None)
    program = None
    try:
        if triton_mode:
            report, program = verify_triton(text, timeout_ms, lock=lock, overflow=overflow_mode)
        elif python_mode:
            report, program = verify_python(text, timeout_ms, lock=lock)
        else:
            report = verify_source(text, timeout_ms, lock=lock)
    except SpecLockError as e:
        return _fail(json_mode, "spec_lock", f"规约锁定被破坏: {e}", 3,
                     human=[f"规约锁定被破坏: {e}", "规约只能由人修改；请人工复核后重新 lock。"])
    except PARSE_ERRORS as e:
        return _fail(json_mode, "parse", f"解析失败: {e}", 2)
    except Exception as e:   # 内部错误：不能当作通过
        if not json_mode:
            raise
        return _fail(json_mode, "internal", f"{type(e).__name__}: {e}", 2)
    if json_mode:
        data = report.to_dict()
        data["notes"] = program.notes if program is not None else []
        _print_json(data)
    else:
        print(format_report(report))
        if program is not None:
            for note in program.notes:
                print(f"备注: {note}")
    return {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}[report.status]


if __name__ == "__main__":
    sys.exit(main())
