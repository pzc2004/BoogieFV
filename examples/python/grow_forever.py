def grow_forever(x: int) -> int:
    """TensorLean 的 bug 类别"不终止 / 死锁"（arXiv:2612.05654）：循环永远不结束。

    没写 decreases 时只验证部分正确性（终止的话结果正确），所以这个函数会被判 PASS；
    补上 decreases: x 就会被拒收（见 bugs/cases/infinite_loop/）。

    requires: x > 0
    ensures: result > 0
    invariant: x > 0
    """
    while x > 0:
        x = x + 1
    return x
