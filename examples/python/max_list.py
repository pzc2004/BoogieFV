def max_list(a: list[int]) -> int:
    """requires: len(a) >= 1
    ensures: all(result >= a[j] for j in range(len(a)))
    ensures: any(result == a[j] for j in range(len(a)))
    invariant: 1 <= i and i <= len(a)
    invariant: all(m >= a[j] for j in range(i))
    invariant: any(m == a[j] for j in range(i))
    """
    m = a[0]
    i = 1
    while i < len(a):
        if a[i] > m:
            m = a[i]
        i = i + 1
    return m
