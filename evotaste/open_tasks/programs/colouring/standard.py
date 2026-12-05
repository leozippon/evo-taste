# Standard: DSATUR (Brelaz): repeatedly colour the uncoloured vertex with the most different colours among its
# neighbours (ties: the most uncoloured neighbours, then the lowest number) with the smallest colour none of its
# neighbours has.
import heapq


def colour(n, edges, seed):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    out = [-1] * n
    seen = [set() for _ in range(n)]  # colours among a vertex's neighbours
    free = [len(a) for a in adj]  # uncoloured neighbours
    heap = [(0, -free[v], v) for v in range(n)]
    heapq.heapify(heap)
    while heap:
        s, f, v = heapq.heappop(heap)
        if out[v] >= 0 or (s, f) != (-len(seen[v]), -free[v]):
            continue
        c = 0
        while c in seen[v]:
            c += 1
        out[v] = c
        for u in adj[v]:
            if out[u] < 0:
                seen[u].add(c)
                free[u] -= 1
                heapq.heappush(heap, (-len(seen[u]), -free[u], u))
    return out
