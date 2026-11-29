# Invalid: the greedy rule with the sides named 1 and 2 (a plausible slip), which are not the sides asked for.
def cut(n, edges, seed):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    side = [0] * n
    for v in range(n):
        to = {1: 0, 2: 0}
        for u, w in adj[v]:
            if side[u]:
                to[side[u]] += w
        side[v] = 2 if to[1] >= to[2] else 1
    return side
