def allocate(limit_kw, max_kw, weights=None):
    """Share a power limit among EVs by weighted water-filling.

    Each EV gets at most its own max rate; power an EV cannot use is passed on to the
    others. The total never exceeds limit_kw.
    """
    n = len(max_kw)
    if n == 0:
        return []
    w = [max(float(x), 1e-9) for x in (weights if weights is not None else [1.0] * n)]
    alloc = [0.0] * n
    active = list(range(n))
    remaining = float(limit_kw)
    while active and remaining > 1e-12:
        wsum = sum(w[i] for i in active)
        saturated = [i for i in active
                     if alloc[i] + remaining * w[i] / wsum >= max_kw[i] - 1e-12]
        if not saturated:
            for i in active:
                alloc[i] += remaining * w[i] / wsum
            break
        for i in saturated:
            remaining -= max_kw[i] - alloc[i]
            alloc[i] = max_kw[i]
        active = [i for i in active if i not in saturated]
    return alloc
