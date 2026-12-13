"""bug 分类体系：打印分类树，并对每个样例跑一遍验证器与触发数据重放。

每个样例（bugs/cases/<id>/）包含带 bug 的代码、修好的代码和会出错的数据；重放时并发顺序
是固定下来的（见 boogiefv/schedule.py），所以结果是确定的、可复现的。

用法：
    uv run python tools/bug_taxonomy.py                # 分类树 + 每个样例的结论
    uv run python tools/bug_taxonomy.py --no-replay    # 只跑验证器
    uv run python tools/bug_taxonomy.py --only race    # 只看 id 以 race 开头的节点和样例
    uv run python tools/bug_taxonomy.py --json         # 机器可读的输出
    uv run python tools/bug_taxonomy.py --show ww_scatter   # 打印一个样例的代码与触发数据

退出码：结构有问题或某个样例的结论与预期不符时为 1。
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from boogiefv.bugtax import (ARTIFACTS, REPLAY_LABELS, Taxonomy, check_case,  # noqa: E402
                             explore_case, static_label, summarize)


def main():
    parser = argparse.ArgumentParser(description="bug 分类体系与各样例的检出情况")
    parser.add_argument("--only", help="只看 id 以它开头的节点和样例")
    parser.add_argument("--no-replay", action="store_true", help="不重放，只跑验证器")
    parser.add_argument("--timeout", type=int, default=10000, help="每条验证条件的求解时限（毫秒）")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--show", help="打印一个样例的代码和触发数据")
    parser.add_argument("--explore", action="store_true",
                        help="对每个样例穷举交错（DPOR），列出有几种最终状态")
    parser.add_argument("--max-explored", type=int, default=2000, help="穷举时重放次数的上限")
    args = parser.parse_args()

    taxonomy = Taxonomy(ROOT / "bugs")
    if args.show:
        case = taxonomy.cases[args.show]
        for artifact in ARTIFACTS:
            path = getattr(case, artifact)
            if path:
                print(f"===== {artifact}: {path.relative_to(ROOT)}")
                print(path.read_text(encoding="utf-8"))
        print("===== 触发数据")
        print(json.dumps(case.trigger_for("buggy"), ensure_ascii=False, indent=2))
        return 0

    issues = taxonomy.problems()
    if args.only:
        taxonomy.nodes = {k: v for k, v in taxonomy.nodes.items() if k.startswith(args.only)}
        taxonomy.cases = {k: v for k, v in taxonomy.cases.items() if k.startswith(args.only)}
    results = {case_id: check_case(case, args.timeout, not args.no_replay)
               for case_id, case in taxonomy.cases.items()}
    bad = [case_id for case_id, verdicts in results.items()
           if not all(v.ok for v in verdicts.values())]

    if args.json:
        print(json.dumps({
            "problems": issues,
            "summary": summarize(results),
            "cases": {case_id: {name: {"static": v.static, "replay": v.replay, "ok": v.ok,
                                       "detail": v.detail, "replay_detail": v.replay_detail}
                                for name, v in verdicts.items()}
                      for case_id, verdicts in results.items()},
        }, ensure_ascii=False, indent=2))
    else:
        print("\n".join(taxonomy.render(results)))
        print()
        counts = summarize(results)
        print("带 bug 的代码共 {} 个：".format(len(results))
              + "，".join(f"{label} {n}" for label, n in counts.items() if n))
        for case_id in bad:
            for name, verdict in results[case_id].items():
                if not verdict.ok:
                    replay = (f"，重放 {REPLAY_LABELS[verdict.replay]}"
                              f"（{verdict.replay_detail}）" if verdict.replay else "")
                    print(f"与预期不符：{case_id} / {name}："
                          f"静态 {static_label(name, verdict.static)}（{verdict.detail}）"
                          f"{replay}")
        for issue in issues:
            print(f"结构问题：{issue}")
        if args.explore:
            print("\n穷举交错（DPOR）：")
            for case_id, case in taxonomy.cases.items():
                cells = []
                for artifact in ("buggy", "fixed"):
                    try:
                        ex = explore_case(case, artifact, args.max_explored)
                    except Exception as e:   # 前端拒绝等：如实写出来
                        cells.append(f"{artifact}: 无法穷举（{type(e).__name__}）")
                        continue
                    if ex is None:
                        cells.append(f"{artifact}: 不支持")
                        continue
                    cells.append(f"{artifact}: {ex.executions} 条执行、{len(ex.states)} 种最终状态"
                                 + ("" if ex.complete else "（未穷尽）"))
                print(f"  {case_id:24} " + "；".join(cells))
    return 1 if issues or bad else 0


if __name__ == "__main__":
    sys.exit(main())
