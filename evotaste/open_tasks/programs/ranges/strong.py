# Strong: the shortest spanning tree's powers (each point reaching its farthest tree neighbour), then lowering: a
# point's power drops to the lowest level (the squared distance to one of its nearest points) at which it still reaches,
# through chains, every point it reached directly before; since only its own arcs go, every point then still reaches
# every other. Points are lowered in random order, each by a binary search over its levels, while one drops. Then,
# again and again, a random point's power rises by one or two levels, the points it now reaches and its ten nearest
# are lowered again, and the result is kept when the sum is no larger. The smallest sum seen is returned. The amount of
# search is counted in reachability searches, weighted by the number of points.
import bisect
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 50000  # searches at EFFORT 1, one counting the number of points / 100


def transmit(points, seed):
    rng = random.Random(seed)
    P = np.array(points, dtype=np.int64)
    n = len(points)
    D = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    near, level = [], []
    for i, row in enumerate(np.argsort(D, axis=1, kind="stable").tolist()):
        js = [j for j in row if j != i]
        near.append(js)
        level.append([int(D[i, j]) for j in js])
    inside = np.zeros(n, bool)
    inside[0] = True
    best_d, link = D[0].copy(), np.zeros(n, int)
    power = [0] * n
    for _ in range(n - 1):
        u = int(np.argmin(np.where(inside, np.iinfo(np.int64).max, best_d)))
        v = int(link[u])
        power[u] = max(power[u], int(D[u, v]))
        power[v] = max(power[v], int(D[u, v]))
        inside[u] = True
        closer = D[u] < best_d
        best_d = np.where(closer, D[u], best_d)
        link = np.where(closer, u, link)
    k = [bisect.bisect_right(level[i], power[i]) for i in range(n)]  # each point reaches its k nearest
    work = 0

    def keeps(i, fewer):
        """Whether point i, reaching only its `fewer` nearest, still reaches the ones it would drop."""
        nonlocal work
        work += n / 100
        old, k[i] = k[i], fewer
        wanted = set(near[i][fewer:old])
        seen, stack = {i}, [i]
        while stack and wanted:
            u = stack.pop()
            for v in near[u][:k[u]]:
                if v not in seen:
                    seen.add(v)
                    wanted.discard(v)
                    stack.append(v)
        k[i] = old
        return not wanted

    def lower(i):
        """Point i to its lowest level that keeps every point reachable; whether it dropped."""
        cuts = [c for c in range(1, k[i]) if level[i][c - 1] < level[i][c]]  # reaching its c nearest is a level
        lo, hi = 0, len(cuts)  # cuts[hi:] keep it (hi == len: none tried yet)
        while lo < hi:
            mid = (lo + hi) // 2
            if keeps(i, cuts[mid]):
                hi = mid
            else:
                lo = mid + 1
        if hi < len(cuts):
            k[i] = cuts[hi]
            return True
        return False

    def total():
        return sum(level[i][k[i] - 1] for i in range(n))

    def descend(nodes):
        changed = True
        while changed and work < EFFORT * WORK:
            changed = False
            for i in rng.sample(nodes, len(nodes)):
                changed |= lower(i)
                if work >= EFFORT * WORK:
                    return

    descend(list(range(n)))
    current, current_total = list(k), total()
    best, best_total = list(k), current_total
    while work < EFFORT * WORK:
        i = rng.randrange(n)
        before = k[i]
        for _ in range(rng.randint(1, 2)):
            if k[i] < n - 1:
                k[i] = bisect.bisect_right(level[i], level[i][k[i]])  # the next level up
        descend(sorted(set(near[i][before:k[i]]) | set(near[i][:10])))
        now = total()
        if now <= current_total:
            current, current_total = list(k), now
            if now < best_total:
                best, best_total = list(k), now
        else:
            k = list(current)
    return [level[i][best[i] - 1] for i in range(n)]
