# Invalid: breadth-first numbering from vertex 0 with numbers from 1 to n (a plausible off-by-one), so one number is
# out of range.
from collections import deque


def number(n, edges, seed):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    seen, order = [False] * n, []
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = True
        queue = deque([start])
        while queue:
            v = queue.popleft()
            order.append(v)
            for u in adj[v]:
                if not seen[u]:
                    seen[u] = True
                    queue.append(u)
    out = [0] * n
    for i, v in enumerate(order):
        out[v] = i + 1
    return out
