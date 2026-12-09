def sum_to(n: int) -> int:
    """requires: n >= 0
    ensures: 2 * result == n * (n - 1)
    invariant: 0 <= i and i <= n
    invariant: 2 * s == i * (i - 1)
    """
    s = 0
    i = 0
    while i < n:
        s = s + i + 1
        i = i + 1
    return s
