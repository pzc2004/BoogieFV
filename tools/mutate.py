"""变异测试：给 examples/triton 里验证通过的内核注入实现错误，看验证器能否拒收。

只改内核体，不动 docstring 里的规约。每个变异体跑一遍验证器，分三类：
  拒收  验证器给出反例（FAIL）
  前端  前端拒绝（TritonError / ParseError）：变异体不在子集内，或 tiles: 提示对不上
  超时  求解器无法判定（UNKNOWN），按门禁策略也是拒收
  漏过  验证器判 PASS，需要确认是不是等价变异体

加 --gpu 时，漏过的变异体再在 GPU 上跑一遍，与纯 Python 参考实现比对：
0 处不符记为"等价"，否则记为"漏检"（验证器放过了真实的 bug）。GPU 比对由
tools/mutate_gpu.py 用带 Triton 的解释器执行（验证器所在的虚拟环境里没有 Triton），
解释器路径可用环境变量 BOOGIEFV_GPU_PYTHON 指定，默认 /usr/bin/python。

用法：
    uv run python tools/mutate.py            # 只跑验证器
    uv run python tools/mutate.py --gpu      # 漏过的变异体再上 GPU
    uv run python tools/mutate.py --max-survivors 8   # 漏过的变异体超过 8 个时以非零退出（CI 用）
"""
import ast
import copy
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from boogiefv.parser import ParseError                      # noqa: E402
from boogiefv.triton import TritonError, find_kernel, verify_triton  # noqa: E402

EXAMPLES = ROOT / "examples" / "triton"
# 只列功能规约独立于实现的内核。atomic_scatter_add 的功能规约里，每个 lane 的贡献
# 取自内核的 tl.atomic_add 语句本身（规约说的是"原子更新一个不丢"），改掉下标算法
# 不会被检出，所以不在功能检出率的统计里。
KERNELS = ["vector_add", "vector_add_ovf", "scale", "relu", "inplace_add",
           "add2d", "transpose", "gather", "maxpool1d", "loop_store", "tile_max",
           "clamp", "add_f32", "relu_f32", "row_sum", "blocksum"]
MAX_PER_KERNEL = 200

BIN_OPS = [ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod]
BIN_NAME = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.Mod: "%",
            ast.Div: "/"}
CMP_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
            ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
FUNC_SWAP = {"tl.maximum": "tl.minimum", "tl.minimum": "tl.maximum",
             "tl.max": "tl.min", "tl.min": "tl.max", "tl.sum": "tl.max"}


def func_name(node):
    if isinstance(node, ast.Attribute):
        return f"{node.value.id if isinstance(node.value, ast.Name) else '?'}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else "?"


def add_chain_names(node):
    """加法链上出现的所有变量名。"""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return add_chain_names(node.left) | add_chain_names(node.right)
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def is_pointer_expr(node):
    """<指针参数> + <偏移>：改了它就不再是合法的指针表达式，不算实现错误。"""
    return isinstance(node, ast.BinOp) and any(n.endswith("_ptr") for n in add_chain_names(node))


def is_positive_int(node):
    return (isinstance(node, ast.Constant) and isinstance(node.value, int)
            and not isinstance(node.value, bool) and node.value > 0)


def short(source, node):
    text = ast.get_source_segment(source, node) or ast.unparse(node)
    return " ".join(text.split())[:60]


def sites(kernel):
    """内核体（不含 docstring）里可以改的地方。"""
    for stmt in kernel.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) \
                and isinstance(stmt.value.value, str):
            continue
        yield from ast.walk(stmt)


def mutations(source):
    """生成 (描述, 变异后的源码)。"""
    tree = ast.parse(source)
    kernel = find_kernel(tree)
    found = []
    # f32 内核多一个变异：/ 换成别的运算符
    ops = BIN_OPS + [ast.Div] if "= f32" in source else BIN_OPS
    for node in sites(kernel):
        if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS and not is_pointer_expr(node):
            for op in ops:
                if op is type(node.op):
                    continue
                if op in (ast.FloorDiv, ast.Mod) and not is_positive_int(node.right):
                    continue   # 除数不是正整数常量：不在子集内
                if True:
                    found.append((node, f"{short(source, node)} 的 {BIN_NAME[type(node.op)]} 改成 {BIN_NAME[op]}",
                                  lambda n, op=op: setattr(n, "op", op())))
            if isinstance(node.left, ast.Name) and isinstance(node.right, ast.Name) \
                    and node.left.id != node.right.id:
                found.append((node, f"{short(source, node)} 的右操作数改成 {node.left.id}",
                              lambda n: setattr(n, "right", copy.deepcopy(n.left))))
                found.append((node, f"{short(source, node)} 的左操作数改成 {node.right.id}",
                              lambda n: setattr(n, "left", copy.deepcopy(n.right))))
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) \
                    and not isinstance(node.right.value, bool) \
                    and not isinstance(node, (ast.Slice,)):
                for delta in (1, -1):
                    found.append((node, f"{short(source, node)} 的常数 {node.right.value} 改成 {node.right.value + delta}",
                                  lambda n, d=delta: setattr(n, "right", ast.Constant(value=n.right.value + d))))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP_SWAP:
            op = CMP_SWAP[type(node.ops[0])]
            found.append((node, f"{short(source, node)} 的比较运算符改成 {ast.unparse(ast.Compare(left=ast.Name('a'), ops=[op()], comparators=[ast.Name('b')]))[2:-2]}",
                          lambda n, op=op: n.ops.__setitem__(0, op())))
        elif isinstance(node, ast.BoolOp):
            other = ast.Or if isinstance(node.op, ast.And) else ast.And
            found.append((node, f"{short(source, node)} 的 {'and' if other is ast.Or else 'or'} 互换",
                          lambda n, other=other: setattr(n, "op", other())))
        elif isinstance(node, ast.Call):
            name = func_name(node.func)
            if name in ("tl.load", "tl.store"):
                for kw in list(node.keywords):
                    if kw.arg in ("mask", "other"):
                        found.append((node, f"{short(source, node)} 去掉 {kw.arg}=",
                                      lambda n, arg=kw.arg: n.keywords.__setitem__(
                                          slice([k.arg for k in n.keywords].index(arg),
                                                [k.arg for k in n.keywords].index(arg) + 1), [])))
                if name == "tl.store" and len(node.args) >= 2:
                    found.append((node, f"{short(source, node)} 写入的值取负",
                                  lambda n: n.args.__setitem__(1, ast.UnaryOp(op=ast.USub(), operand=n.args[1]))))
            elif name == "tl.program_id":
                found.append((node, f"{short(source, node)} 的 axis 换成另一个轴",
                              lambda n: setattr(n, "args", [ast.Constant(value=1 - n.args[0].value)])
                              if n.args else setattr(n, "keywords", [ast.keyword(arg="axis", value=ast.Constant(value=1 - n.keywords[0].value.value))])))
            elif name == "tl.arange" and len(node.args) == 2:
                for delta in (1, -1):
                    found.append((node, f"{short(source, node)} 的块长 {delta:+d}",
                                  lambda n, d=delta: n.args.__setitem__(
                                      1, ast.BinOp(left=n.args[1], op=ast.Add(), right=ast.Constant(value=d)))))
            elif name == "range" and 1 <= len(node.args) <= 2:
                for delta in (1, -1):
                    found.append((node, f"{short(source, node)} 的上界 {delta:+d}",
                                  lambda n, d=delta: n.args.__setitem__(
                                      -1, ast.BinOp(left=n.args[-1], op=ast.Add(), right=ast.Constant(value=d)))))
            elif name in FUNC_SWAP:
                found.append((node, f"{short(source, node)} 的函数换成 {FUNC_SWAP[name]}",
                              lambda n, other=FUNC_SWAP[name]: setattr(
                                  n.func, "attr" if isinstance(n.func, ast.Attribute) else "id",
                                  other.split(".")[-1])))
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple) \
                and len(node.slice.elts) == 2:
            first, second = node.slice.elts
            if isinstance(second, ast.Constant) and second.value is None:
                found.append((node, f"{short(source, node)} 的下标换成 [None, :]",
                              lambda n: setattr(n, "slice", ast.Tuple(elts=[n.slice.elts[1], n.slice.elts[0]], ctx=ast.Load()))))
            elif isinstance(first, ast.Constant) and first.value is None:
                found.append((node, f"{short(source, node)} 的下标换成 [:, None]",
                              lambda n: setattr(n, "slice", ast.Tuple(elts=[n.slice.elts[1], n.slice.elts[0]], ctx=ast.Load()))))
    found = found[:MAX_PER_KERNEL]
    seen, results = set(), []
    for node, description, apply in found:
        line = getattr(node, "lineno", 0)
        mutated = copy.deepcopy(tree)
        target = _locate(mutated, kernel, node)
        apply(target)
        text = ast.unparse(mutated)
        if text != source and text not in seen:
            seen.add(text)
            results.append((line, description, text))
    return results


def _locate(tree, kernel, node):
    """在深拷贝里找到与 node 对应的节点：按语句序号和节点序号定位。"""
    original = [n for stmt in kernel.body for n in ast.walk(stmt)]
    copy_kernel = find_kernel(tree)
    copied = [n for stmt in copy_kernel.body for n in ast.walk(stmt)]
    return copied[original.index(node)]


def classify(text):
    try:
        report, _ = verify_triton(text)
    except (TritonError, ParseError) as e:
        return "前端", str(e)
    if report.status == "FAIL":
        failed = sorted({r.vc.description.split("]")[0] + "]" for r in report.results
                         if r.status == "invalid"})
        return "拒收", "、".join(failed)
    if report.status == "PASS":
        return "漏过", ""
    return "超时", "求解器无法判定，按拒收处理"


def main(argv):
    use_gpu = "--gpu" in argv
    verbose = "--verbose" in argv
    max_survivors = int(argv[argv.index("--max-survivors") + 1]) if "--max-survivors" in argv else None
    total = {"拒收": 0, "前端": 0, "超时": 0, "漏过": 0}
    rows, survivors = [], []
    print(f"{'内核':<18}{'变异体':>6}{'拒收':>6}{'前端':>6}{'超时':>6}{'漏过':>6}")
    for name in KERNELS:
        source = (EXAMPLES / f"{name}.py").read_text(encoding="utf-8")
        counts = {"拒收": 0, "前端": 0, "超时": 0, "漏过": 0}
        for line, description, text in mutations(source):
            verdict, detail = classify(text)
            counts[verdict] += 1
            if verbose:
                print(f"    第 {line:>2} 行  {verdict:<7} {description}  {detail}")
            if verdict == "漏过":
                survivors.append((name, line, description, verdict, detail, text))
        for key in total:
            total[key] += counts[key]
        rows.append((name, sum(counts.values()), counts))
        print(f"{name:<18}{sum(counts.values()):>6}{counts['拒收']:>6}{counts['前端']:>6}"
              f"{counts['超时']:>6}{counts['漏过']:>6}")
    print(f"{'合计':<18}{sum(total.values()):>6}{total['拒收']:>6}{total['前端']:>6}"
          f"{total['超时']:>6}{total['漏过']:>6}")

    print(f"\n漏过的变异体（{len(survivors)} 个）：")
    for name, line, description, verdict, detail, text in survivors:
        print(f"  {name:<16}第 {line:>2} 行  {description}  [{verdict}]")
    if max_survivors is not None and len(survivors) > max_survivors:
        print(f"\n漏过的变异体超过上限 {max_survivors} 个")
        return 1
    if use_gpu:
        # 验证器所在的虚拟环境里没有 Triton，GPU 比对交给带 Triton 的解释器跑
        import json
        import os
        import subprocess
        import tempfile
        path = pathlib.Path(tempfile.mkdtemp()) / "survivors.json"
        path.write_text(json.dumps([{"name": name, "text": text}
                                    for name, _l, _d, _v, _x, text in survivors], ensure_ascii=False),
                        encoding="utf-8")
        python = os.environ.get("BOOGIEFV_GPU_PYTHON", "/usr/bin/python")
        sys.stdout.flush()   # 子进程的输出直接写终端，先把表刷出去
        return subprocess.run([python, str(ROOT / "tools" / "mutate_gpu.py"), str(path)],
                              cwd=tempfile.gettempdir()).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
