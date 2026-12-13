def count_down(x: int) -> int:
    """循环变量不收敛的修法：循环变量朝结束条件走。

    requires: x >= 0
    ensures: result == 0
    invariant: x >= 0
    decreases: x
    """
    while x > 0:
        x = x - 1
    return x
