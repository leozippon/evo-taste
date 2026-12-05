# Invalid: the heaviest vertices first, each chosen when none of its neighbours is, but the neighbours are read from the
# edges in one direction only (a plausible bug), so some chosen vertices are joined.
def select(n, edges, weights, seed):
    after = [[] for _ in range(n)]
    for u, v in edges:
        after[u].append(v)
    chosen = [False] * n
    for v in sorted(range(n), key=lambda v: -weights[v]):
        chosen[v] = not any(chosen[u] for u in after[v])
    return [v for v in range(n) if chosen[v]]
