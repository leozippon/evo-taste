# Standard: the commodities one at a time, the largest demands first, each along the path that adds the least cost to
# the roads as loaded by the commodities sent before it (Dijkstra on the added costs).
import heapq

PENALTY = 10


def send(n, roads, commodities, seed):
    near = [[] for _ in range(n)]
    for e, (u, v, _, _) in enumerate(roads):
        near[u].append((v, e))
        near[v].append((u, e))
    load = [0] * len(roads)

    def cost(e, x):
        _, _, length, capacity = roads[e]
        return length * x + PENALTY * max(0, x - capacity) ** 2

    paths = [None] * len(commodities)
    for k in sorted(range(len(commodities)), key=lambda k: (-commodities[k][2], k)):
        s, t, d = commodities[k]
        dist, back, heap = {s: 0}, {s: (s, -1)}, [(0, s)]
        while heap:
            du, u = heapq.heappop(heap)
            if u == t:
                break
            if du > dist[u]:
                continue
            for v, e in near[u]:
                dv = du + cost(e, load[e] + d) - cost(e, load[e])
                if dv < dist.get(v, float("inf")):
                    dist[v], back[v] = dv, (u, e)
                    heapq.heappush(heap, (dv, v))
        path, v = [t], t
        while v != s:
            v, e = back[v]
            load[e] += d
            path.append(v)
        paths[k] = path[::-1]
    return paths
