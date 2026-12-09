def sum_list(a: list[int]) -> int:
    """ensures: result == sum(a, 0, len(a))
    invariant: s == sum(a, 0, i)
    """
    s = 0
    for i in range(len(a)):
        s = s + a[i]
    return s
