# Standard: the distance-network heuristic of Kou, Markowsky and Berman: a minimum spanning tree of the terminals'
# shortest-path distances, its edges expanded into shortest paths, a minimum spanning tree of the edges so found, and
# leaves that are not terminals pruned.
import heapq


def _dijkstra(adj, s):
    dist, pred = {s: 0}, {s: None}
    heap = [(0, s)]
    while heap:
        d, x = heapq.heappop(heap)
        if d > dist[x]:
            continue
        for y, w, j in adj[x]:
            if d + w < dist.get(y, float("inf")):
                dist[y], pred[y] = d + w, j
                heapq.heappush(heap, (d + w, y))
    return dist, pred


def _prune(n, edges, chosen, terminals):
    """A minimum spanning forest of the chosen edges, then non-terminal leaves removed until none is left."""
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = []
    for j in sorted(chosen, key=lambda j: edges[j][2]):
        u, v, _ = edges[j]
        if root(u) != root(v):
            parent[root(u)] = root(v)
            tree.append(j)
    keep = set(terminals)
    tree = set(tree)
    while True:
        degree = {}
        for j in tree:
            for x in edges[j][:2]:
                degree[x] = degree.get(x, 0) + 1
        leaves = {j for j in tree if any(degree[x] == 1 and x not in keep for x in edges[j][:2])}
        if not leaves:
            return sorted(tree)
        tree -= leaves


def connect(n, edges, terminals, seed):
    adj = [[] for _ in range(n)]
    for j, (u, v, w) in enumerate(edges):
        adj[u].append((v, w, j))
        adj[v].append((u, w, j))
    paths = {t: _dijkstra(adj, t) for t in terminals}
    first = terminals[0]
    key = {b: (paths[first][0][b], first) for b in terminals[1:]}  # Prim's algorithm on the terminals' distances
    chosen = set()
    while key:
        b = min(key, key=lambda b: key[b])
        a = key.pop(b)[1]
        pred, x = paths[a][1], b
        while pred[x] is not None:
            j = pred[x]
            chosen.add(j)
            u, v, _ = edges[j]
            x = u if v == x else v
        for c in key:
            if paths[b][0][c] < key[c][0]:
                key[c] = (paths[b][0][c], b)
    return _prune(n, edges, chosen, terminals)
