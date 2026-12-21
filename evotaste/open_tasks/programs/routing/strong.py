# Strong: the greedy's paths (the largest demands first, each along the path that adds the least cost to the roads as
# loaded before it), then rerouting: each commodity in turn, in random order, is taken off the roads and sent again
# along the path that adds the least cost (which never costs more than its old path); once a round changes no path,
# two to five random commodities are sent along the cheapest paths under costs scaled by random factors from 1 to 3,
# the rounds run again, and the result is kept when it costs no more. Paths are searched by A*: on the grid a road adds
# at least its length (1 or more) times the demand, so the demand times the number of rows and columns still to cross
# never exceeds what is left to pay. The cheapest paths seen are returned. The amount of search is counted in paths
# searched, weighted by the number of crossings.
import heapq
import random

EFFORT = 1.0  # scales the amount of search
WORK = 6000  # paths searched at EFFORT 1, one counting the number of crossings / 100
PENALTY = 10


def send(n, roads, commodities, seed):
    rng = random.Random(seed)
    near = [[] for _ in range(n)]
    for e, (u, v, _, _) in enumerate(roads):
        near[u].append((v, e))
        near[v].append((u, e))
    load = [0] * len(roads)
    work = 0
    side = round(n ** 0.5)
    grid = side * side == n and all(v - u in (1, side) for u, v, _, _ in roads)

    def cost(e, x):
        _, _, length, capacity = roads[e]
        return length * x + PENALTY * max(0, x - capacity) ** 2

    def total():
        return sum(cost(e, x) for e, x in enumerate(load))

    def search(k, scale=None):
        """Commodity k's path adding the least cost to the roads as loaded now (each road's added cost times its
        scale, if given); returns its crossings and roads."""
        nonlocal work
        work += n / 100
        s, t, d = commodities[k]
        tr, tc = divmod(t, side)

        def left(v):
            return d * (abs(v // side - tr) + abs(v % side - tc)) if grid else 0

        dist, back, heap = {s: 0}, {s: (s, -1)}, [(left(s), 0, s)]
        while heap:
            _, du, u = heapq.heappop(heap)
            if u == t:
                break
            if du > dist[u]:
                continue
            for v, e in near[u]:
                added = cost(e, load[e] + d) - cost(e, load[e])
                dv = du + (added * scale[e] if scale else added)
                if dv < dist.get(v, float("inf")):
                    dist[v], back[v] = dv, (u, e)
                    heapq.heappush(heap, (dv + left(v), dv, v))
        path, edges, v = [t], [], t
        while v != s:
            v, e = back[v]
            edges.append(e)
            path.append(v)
        return path[::-1], edges

    def place(k, path, edges, sign):
        for e in edges:
            load[e] += sign * commodities[k][2]

    paths, used = [None] * len(commodities), [None] * len(commodities)
    for k in sorted(range(len(commodities)), key=lambda k: (-commodities[k][2], k)):
        paths[k], used[k] = search(k)
        place(k, paths[k], used[k], 1)

    def rounds():
        changed = True
        while changed and work < EFFORT * WORK:
            changed = False
            for k in rng.sample(range(len(commodities)), len(commodities)):
                place(k, paths[k], used[k], -1)
                path, edges = search(k)
                if path != paths[k]:
                    before = sum(cost(e, load[e] + commodities[k][2]) - cost(e, load[e]) for e in used[k])
                    after = sum(cost(e, load[e] + commodities[k][2]) - cost(e, load[e]) for e in edges)
                    if after < before:
                        paths[k], used[k] = path, edges
                        changed = True
                place(k, paths[k], used[k], 1)
                if work >= EFFORT * WORK:
                    return

    rounds()
    current = (list(paths), list(used), list(load), total())
    best, best_cost = list(paths), current[3]
    while work < EFFORT * WORK:
        scale = [rng.uniform(1, 3) for _ in roads]
        for k in rng.sample(range(len(commodities)), rng.randint(2, 5)):
            place(k, paths[k], used[k], -1)
            paths[k], used[k] = search(k, scale)
            place(k, paths[k], used[k], 1)
        rounds()
        now = total()
        if now <= current[3]:
            current = (list(paths), list(used), list(load), now)
            if now < best_cost:
                best, best_cost = list(paths), now
        else:
            paths, used, load = list(current[0]), list(current[1]), list(current[2])
    return best
