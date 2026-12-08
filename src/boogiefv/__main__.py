"""命令行入口：python -m boogiefv [--json] [--triton] <文件> [超时毫秒]

退出码：0 = PASS，1 = FAIL（有反例），2 = UNKNOWN 或输入错误。
--json 时输出结构化验证报告，否则输出人类可读文本。
--triton 时把输入当作 @triton.jit 内核，先翻译成 Boogie++ 再验证。
"""
import json
import sys

from .parser import ParseError
from .triton_frontend import TritonError, verify_triton
from .verify import format_report, verify_source


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    json_mode = "--json" in argv
    triton_mode = "--triton" in argv
    argv = [arg for arg in argv if arg not in ("--json", "--triton")]
    if len(argv) < 1:
        print(__doc__)
        return 2
    path = argv[0]
    timeout_ms = int(argv[1]) if len(argv) > 1 else 10000
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        print(f"读取文件失败: {e}")
        return 2
    program = None
    try:
        if triton_mode:
            report, program = verify_triton(text, timeout_ms)
        else:
            report = verify_source(text, timeout_ms)
    except (ParseError, TritonError) as e:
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
