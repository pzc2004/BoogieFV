"""命令行入口：python -m boogiefv <文件.imp> [超时毫秒]

退出码：0 = PASS，1 = FAIL（有反例），2 = UNKNOWN 或输入错误。
"""
import sys

from .parser import ParseError
from .verify import format_report, verify_source


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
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
    try:
        report = verify_source(text, timeout_ms)
    except ParseError as e:
        print(f"解析失败: {e}")
        return 2
    print(format_report(report))
    return {"PASS": 0, "FAIL": 1, "UNKNOWN": 2}[report.status]


if __name__ == "__main__":
    sys.exit(main())
