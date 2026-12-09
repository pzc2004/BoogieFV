def last_plus_one(a: list[int]) -> int:
    """requires: len(a) >= 1
    ensures: result == a[len(a) - 1] + 1
    """
    n = len(a)
    return a[n] + 1
