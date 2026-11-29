# Invalid: the distance-network heuristic that returns the chosen edges as [u, v] pairs instead of their indices (a
# plausible misreading of what to return).
import heapq


def connect(n, edges, terminals, seed):
    adj = [[] for _ in range(n)]
    for j, (u, v, w) in enumerate(edges):
        adj[u].append((v, w, j))
        adj[v].append((u, w, j))
    chosen, in_tree = set(), {terminals[0]}
    for t in terminals[1:]:
        dist, pred, heap = {t: 0}, {t: None}, [(0, t)]
        while heap:
            d, x = heapq.heappop(heap)
            if x in in_tree:
                break
            if d > dist[x]:
                continue
            for y, w, j in adj[x]:
                if d + w < dist.get(y, float("inf")):
                    dist[y], pred[y] = d + w, j
                    heapq.heappush(heap, (d + w, y))
        while pred[x] is not None:
            j = pred[x]
            chosen.add(j)
            in_tree.add(x)
            u, v, _ = edges[j]
            x = u if v == x else v
        in_tree.add(t)
    return [edges[j][:2] for j in sorted(chosen)]
