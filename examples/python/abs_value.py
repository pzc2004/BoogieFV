def abs_value(x: int) -> int:
    """ensures: result >= 0
    ensures: result == x or result == 0 - x
    """
    if x >= 0:
        return x
    else:
        return 0 - x
