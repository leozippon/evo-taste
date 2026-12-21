# Standard: set aside, again and again, every vertex that no remaining arc enters or none leaves (it lies on no
# cycle); then remove the remaining vertex with the most arcs in times arcs out, and repeat until nothing remains.
def cut(n, arcs, seed):
    succ, pred = [set() for _ in range(n)], [set() for _ in range(n)]
    for u, v in arcs:
        succ[u].add(v)
        pred[v].add(u)
    alive = set(range(n))
    removed = []

    def drop(v):
        alive.discard(v)
        for w in succ[v]:
            pred[w].discard(v)
        for w in pred[v]:
            succ[w].discard(v)

    while alive:
        stack = [v for v in alive if not succ[v] or not pred[v]]
        while stack:
            v = stack.pop()
            if v in alive:
                near = succ[v] | pred[v]
                drop(v)
                stack += [w for w in near if w in alive and (not succ[w] or not pred[w])]
        if alive:
            v = max(alive, key=lambda v: (len(pred[v]) * len(succ[v]), -v))
            drop(v)
            removed.append(v)
    return removed
