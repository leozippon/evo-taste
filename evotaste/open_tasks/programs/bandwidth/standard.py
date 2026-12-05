# Standard: the ordering of Cuthill and McKee: breadth-first search from a pseudo-peripheral vertex (found as George
# and Liu propose), visiting each vertex's unnumbered neighbours by increasing degree; component after component.
from collections import deque


def _levels(adj, root):
    depth, queue, order = {root: 0}, deque([root]), []
    while queue:
        v = queue.popleft()
        order.append(v)
        for u in adj[v]:
            if u not in depth:
                depth[u] = depth[v] + 1
                queue.append(u)
    return depth, order


def _peripheral(adj, start):
    v, ecc = start, -1
    while True:
        depth, order = _levels(adj, v)
        far = depth[order[-1]]
        if far <= ecc:
            return v
        ecc = far
        v = min((u for u in order if depth[u] == far), key=lambda u: (len(adj[u]), u))


def number(n, edges, seed):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    seen, order = [False] * n, []
    for start in sorted(range(n), key=lambda v: (len(adj[v]), v)):
        if seen[start]:
            continue
        root = _peripheral(adj, start)
        seen[root] = True
        queue = deque([root])
        while queue:
            v = queue.popleft()
            order.append(v)
            for u in sorted((u for u in adj[v] if not seen[u]), key=lambda u: (len(adj[u]), u)):
                seen[u] = True
                queue.append(u)
    out = [0] * n
    for i, v in enumerate(order):
        out[v] = i
    return out
