"""docstring 里的规约行解析（requires / ensures / size / covers / tiles / dtype …）。"""

from .model import SPEC_KEYS, TritonError


def parse_module_spec(doc: str) -> dict:
    """文件级规约（模块 docstring）：launch: 声明启动顺序，disjoint: 声明不同内核的缓冲区互不重叠。

    launch: a; b c; d   分号分隔阶段，阶段之间顺序执行；同一阶段里的内核并发执行。
    disjoint: a.out_ptr b.x_ptr   缓冲区写成 <内核名>.<指针参数>。
    alias: a.flag_ptr b.flag_ptr   这两个指针参数是同一块缓冲区（后一个内核等前一个内核置的标志）。
    """
    spec = {"launch": [], "disjoint": [], "alias": []}
    for raw in (doc or "").splitlines():
        line = raw.strip()
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key, rest = key.strip(), rest.strip()
        if key == "launch":
            for phase in rest.split(";"):
                names = phase.replace(",", " ").split()
                if names:
                    spec["launch"].append(names)
        elif key in ("disjoint", "alias"):
            names = rest.replace(",", " ").split()
            if len(names) < 2:
                raise TritonError(f"{key}: 至少列出两个缓冲区（写成 <内核名>.<指针参数>）")
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    spec[key].append(sorted((names[i], names[j])))
    return spec


def parse_spec(doc: str) -> dict:
    spec = {"requires": [], "ensures": [], "assumes": [], "size": {}, "const": {},
            "pointers": None, "covers": {}, "tiles": {}, "overflow": None, "invariant": [],
            "disjoint": [], "dtype": {}, "barrier": [], "release": [], "locks": [],
            "lock_invariant": None}
    for raw in (doc or "").splitlines():
        line = raw.strip()
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key, rest = key.strip(), rest.strip()
        head = key.split()[0] if key else ""
        if head == "invariant":   # invariant: <表达式>，或 invariant <循环变量>: <表达式>
            name = key[len(head):].strip()
            if not rest:
                raise TritonError("invariant 行需要写成 invariant: <表达式> 或 invariant <循环变量>: <表达式>")
            spec["invariant"].append((name or None, rest))
            continue
        if key not in SPEC_KEYS:
            continue
        if key == "locks":
            spec["locks"] = rest.replace(",", " ").split()
        elif key in ("requires", "ensures", "assumes", "barrier", "release"):
            spec[key].append(rest)
        elif key == "lock_invariant":
            if spec["lock_invariant"] is not None:
                raise TritonError("lock_invariant: 只能写一行")
            spec["lock_invariant"] = rest
        elif key in ("size", "const"):
            if "=" not in rest:
                raise TritonError(f"{key}: 行需要写成 名字 = 表达式")
            name, expr = rest.split("=", 1)
            name, expr = name.strip(), expr.strip()
            spec[key][name] = int(expr) if key == "const" else expr
        elif key == "covers":
            if "=" not in rest or " where " not in rest:
                raise TritonError("covers: 行需要写成 <指针> = <地址表达式> where <下标范围>")
            lhs, cond = rest.split(" where ", 1)
            name, expr = lhs.split("=", 1)
            spec["covers"][name.strip()] = (expr.strip(), cond.strip())
        elif key == "overflow":
            spec["overflow"] = rest
        elif key == "dtype":
            if "=" not in rest:
                raise TritonError("dtype: 行需要写成 <指针> = f32")
            name, ty = (part.strip() for part in rest.split("=", 1))
            if ty not in ("f32", "int"):
                raise TritonError(f"dtype: 只支持 f32 和 int，遇到 {ty!r}")
            spec["dtype"][name] = ty
        elif key == "disjoint":
            names = rest.replace(",", " ").split()
            if len(names) < 2:
                raise TritonError("disjoint: 至少列出两个指针")
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    spec["disjoint"].append((names[i], names[j]))
        elif key == "tiles":
            for item in rest.split(","):
                if "=" not in item:
                    raise TritonError("tiles: 行需要写成 <坐标> = <tile 偏移>, ...")
                name, expr = item.split("=", 1)
                spec["tiles"][name.strip()] = expr.strip()
        else:
            spec["pointers"] = rest.replace(",", " ").split()
    return spec
