# Standard: greedy, each vertex in turn on the side opposite the larger weight of its already placed neighbours.
def cut(n, edges, seed):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    side = [-1] * n
    for v in range(n):
        to = [0, 0]
        for u, w in adj[v]:
            if side[u] >= 0:
                to[side[u]] += w
        side[v] = 1 if to[0] >= to[1] else 0
    return side
