def count_even(a: list[int]) -> int:
    """ensures: result >= 0 and result <= len(a)
    invariant: 0 <= k and k <= len(a)
    invariant: 0 <= n and n <= k
    """
    out: list[int] = []
    n = 0
    for k in range(len(a)):
        if a[k] % 2 == 0:
            out.append(a[k])
            n = n + 1
    return n
