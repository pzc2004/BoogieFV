def last_plus_one(a: list[int]) -> int:
    """index_oob 的修法：下标少 1。

    requires: len(a) >= 1
    ensures: result == a[len(a) - 1] + 1
    """
    n = len(a)
    return a[n - 1] + 1
