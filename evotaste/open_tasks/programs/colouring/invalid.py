# Invalid: two colours by the parity of the breadth-first distance from the first vertex of each component (a plausible
# but wrong shortcut), which gives the two ends of some edge of an odd cycle the same colour.
from collections import deque


def colour(n, edges, seed):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    out = [-1] * n
    for s in range(n):
        if out[s] >= 0:
            continue
        out[s] = 0
        queue = deque([s])
        while queue:
            v = queue.popleft()
            for u in adj[v]:
                if out[u] < 0:
                    out[u] = 1 - out[v]
                    queue.append(u)
    return out
