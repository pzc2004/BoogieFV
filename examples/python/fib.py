def fib(n: int) -> int:
    """requires: n >= 0
    ensures: result >= 0
    invariant: 0 <= i and i <= n
    invariant: a >= 0 and b >= 0
    """
    a = 0
    b = 1
    i = 0
    while i < n:
        t = a + b
        a = b
        b = t
        i = i + 1
    return a
