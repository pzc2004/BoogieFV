"""漏过的变异体在 GPU 上与参考实现比对，由 mutate.py --gpu 调用。

用带 Triton 的解释器运行：
    /usr/bin/python tools/mutate_gpu.py <survivors.json>
survivors.json 是 [{"name": 内核名, "text": 变异后的源码}, ...]。
"""
import ast
import importlib.util
import json
import pathlib
import random
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import gpu_diff  # noqa: E402


def main(path):
    survivors = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    runners = {name: (fn, inputs) for name, _k, fn, _e, inputs in gpu_diff.CASES}
    missed = 0
    for item in survivors:
        module_path = pathlib.Path(tempfile.mkdtemp()) / f"{item['name']}.py"
        module_path.write_text(item["text"], encoding="utf-8")
        spec = importlib.util.spec_from_file_location(f"mutant_{item['name']}", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        kernel = next(getattr(module, n.name) for n in ast.parse(item["text"]).body
                      if isinstance(n, ast.FunctionDef))
        runner, inputs = runners[item["name"]]
        rng = random.Random(20261209)
        try:
            bad = sum(runner(kernel, value, rng) for _label, value in inputs)
        except Exception as e:   # 变异体可能编译不过（例如块长不是 2 的幂）
            print(f"  {item['name']:<16}GPU: 无法运行（{type(e).__name__}），不计入")
            continue
        missed += bad > 0
        print(f"  {item['name']:<16}GPU: {bad} 处不符（{'等价' if bad == 0 else '漏检'}）")
    print(f"\nGPU 上确有差异的漏检：{missed} 个")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
