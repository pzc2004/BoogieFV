def is_sorted(a: list[int]) -> bool:
    """ensures: result == all(a[j] <= a[j + 1] for j in range(len(a) - 1))
    invariant: ok == all(a[j] <= a[j + 1] for j in range(i - 1))
    """
    ok = True
    for i in range(1, len(a)):
        if a[i - 1] > a[i]:
            ok = False
    return ok
