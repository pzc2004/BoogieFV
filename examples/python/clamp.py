def max2(x: int, y: int) -> int:
    """ensures: result >= x and result >= y
    ensures: result == x or result == y
    """
    if x >= y:
        return x
    else:
        return y


def min2(x: int, y: int) -> int:
    """ensures: result <= x and result <= y
    ensures: result == x or result == y
    """
    if x <= y:
        return x
    else:
        return y


def clamp(x: int, lo: int, hi: int) -> int:
    """requires: lo <= hi
    ensures: result >= lo and result <= hi
    """
    return min2(max2(x, lo), hi)
