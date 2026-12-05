# Standard: the greedy rule GWMIN: repeatedly choose the vertex of the largest weight over its number of remaining
# neighbours plus one, and remove it and its neighbours.
import heapq


def select(n, edges, weights, seed):
    adj = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    alive = [True] * n
    degree = [len(a) for a in adj]
    heap = [(-weights[v] / (degree[v] + 1), v) for v in range(n)]
    heapq.heapify(heap)
    chosen = []
    while heap:
        key, v = heapq.heappop(heap)
        if not alive[v] or key != -weights[v] / (degree[v] + 1):
            continue  # removed, or an entry older than the vertex's current degree
        chosen.append(v)
        gone = [v] + [u for u in adj[v] if alive[u]]
        for u in gone:
            alive[u] = False
        for u in gone:
            for x in adj[u]:
                if alive[x]:
                    degree[x] -= 1
                    heapq.heappush(heap, (-weights[x] / (degree[x] + 1), x))
    return sorted(chosen)
