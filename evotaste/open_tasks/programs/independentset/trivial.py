# Trivial: the vertices in turn, each chosen when none of its neighbours is.
def select(n, edges, weights, seed):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    chosen = [False] * n
    for v in range(n):
        chosen[v] = not any(chosen[u] for u in adj[v])
    return [v for v in range(n) if chosen[v]]
