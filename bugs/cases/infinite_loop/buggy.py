def count_down(x: int) -> int:
    """循环变量不朝结束条件走：x = x + 1 永远大于 0。

    requires: x >= 0
    ensures: result == 0
    invariant: x >= 0
    decreases: x
    """
    while x > 0:
        x = x + 1
    return x
