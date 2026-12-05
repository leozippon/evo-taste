# Standard: greedy graph growing: the parts are grown one after another, each from the free vertex with the least
# weight to other free vertices, by repeatedly adding the free vertex whose edges to the part outweigh its edges to the
# other free vertices the most, until the part has its equal share; the last part takes the rest.
import heapq


def partition(n, edges, k, capacity, seed):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    free = [sum(w for _, w in adj[v]) for v in range(n)]  # weight to free vertices
    part = [-1] * n
    for q in range(k - 1):
        share = n // k + (q < n % k)
        inside = [0] * n  # weight to the growing part
        heap = [(free[v], v) for v in range(n) if part[v] < 0]  # key: free - inside, least first
        heapq.heapify(heap)
        taken = 0
        while taken < share:
            key, v = heapq.heappop(heap)
            if part[v] >= 0 or key != free[v] - inside[v]:
                continue
            part[v] = q
            taken += 1
            for u, w in adj[v]:
                if part[u] < 0:
                    free[u] -= w
                    inside[u] += w
                    heapq.heappush(heap, (free[u] - inside[u], u))
    return [k - 1 if q < 0 else q for q in part]
