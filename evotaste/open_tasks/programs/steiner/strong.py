# Strong: the shortest-path heuristic of Takahashi and Matsuyama (grow a tree from a root terminal, each time joining
# the terminal nearest to the tree by its shortest path, with distances kept up to date incrementally), from several
# root terminals; each tree is improved by a minimum spanning tree of the subgraph its vertices induce and by pruning
# leaves that are not terminals; the lightest is kept.
import heapq
import random

EFFORT = 1.0  # scales the number of roots tried
ROOTS = 32


def _grow(n, adj, terminals, root):
    in_tree = [False] * n
    in_tree[root] = True
    dist, pred = [float("inf")] * n, [None] * n
    dist[root] = 0
    heap = [(0, root)]
    edges_used = set()
    left = set(terminals) - {root}
    while True:
        while heap:  # Dijkstra from the whole tree (vertices of the tree at distance 0), improvements only
            d, x = heapq.heappop(heap)
            if d > dist[x]:
                continue
            for y, w, j in adj[x]:
                if d + w < dist[y]:
                    dist[y], pred[y] = d + w, (j, x)
                    heapq.heappush(heap, (d + w, y))
        if not left:
            return edges_used
        t = min(left, key=lambda t: (dist[t], t))
        x = t
        while not in_tree[x]:
            j, y = pred[x]
            edges_used.add(j)
            in_tree[x] = True
            dist[x] = 0
            heapq.heappush(heap, (0, x))
            left.discard(x)
            x = y


def _improve(n, edges, adj, used, terminals):
    """A minimum spanning tree of the subgraph induced by the tree's vertices, then non-terminal leaves pruned."""
    nodes = {x for j in used for x in edges[j][:2]}
    induced = sorted({j for x in nodes for y, w, j in adj[x] if y in nodes}, key=lambda j: (edges[j][2], j))
    parent = {x: x for x in nodes}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = set()
    for j in induced:
        u, v, _ = edges[j]
        if root(u) != root(v):
            parent[root(u)] = root(v)
            tree.add(j)
    keep = set(terminals)
    while True:
        degree = {}
        for j in tree:
            for x in edges[j][:2]:
                degree[x] = degree.get(x, 0) + 1
        leaves = {j for j in tree if any(degree[x] == 1 and x not in keep for x in edges[j][:2])}
        if not leaves:
            return tree
        tree -= leaves


def connect(n, edges, terminals, seed):
    rng = random.Random(seed)
    adj = [[] for _ in range(n)]
    for j, (u, v, w) in enumerate(edges):
        adj[u].append((v, w, j))
        adj[v].append((u, w, j))
    roots = list(terminals)
    rng.shuffle(roots)
    best, best_weight = None, float("inf")
    for r in roots[:max(1, int(EFFORT * ROOTS))]:
        tree = _improve(n, edges, adj, _grow(n, adj, terminals, r), terminals)
        weight = sum(edges[j][2] for j in tree)
        if weight < best_weight:
            best, best_weight = tree, weight
    return sorted(best)
