# Strong: minimum bin slack (Gupta and Ho; Fleszar and Hindi's MBS'), then an iterated local search in the manner of
# Levine and Ducatelle: dissolve the least-filled bin (and sometimes another), let every other bin take free items in
# exchange for smaller ones of its own when that fills it more, put the free items back first fit decreasing, and keep
# the packing whenever it uses no more bins.
import bisect
import random

EFFORT = 1.0  # scales the node limit of the bin-filling search and the number of local-search rounds
NODES = 9000
ROUNDS = 1800


def _least_slack(vals, slack0, limit):
    """Positions in vals (sizes, decreasing) of a subset whose total is at most slack0 and largest."""
    m = len(vals)
    neg = [-v for v in vals]
    suffix = [0] * (m + 1)
    for j in range(m - 1, -1, -1):
        suffix[j] = suffix[j + 1] + vals[j]
    best = [slack0, []]
    nodes = 0

    def dfs(start, slack, chosen):
        nonlocal nodes
        nodes += 1
        p = max(start, bisect.bisect_left(neg, -slack))  # the largest remaining size that fits
        if p >= m:
            return
        if slack - vals[p] < best[0]:
            best[0], best[1] = slack - vals[p], chosen + [p]
        prev = None
        for j in range(p, m):
            if best[0] == 0 or nodes >= limit or slack - suffix[j] >= best[0]:
                return
            if vals[j] != prev:
                prev = vals[j]
                dfs(j + 1, slack - vals[j], chosen + [j])

    dfs(0, slack0, [])
    return best[1]


def _mbs(sizes, capacity, limit):
    rest = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    bins = []
    while rest:
        first, rest = rest[0], rest[1:]
        chosen = set(_least_slack([sizes[i] for i in rest], capacity - sizes[first], limit))
        bins.append([first] + [rest[j] for j in chosen])
        rest = [x for j, x in enumerate(rest) if j not in chosen]
    return bins


def _exchange(bins, free, sizes, capacity):
    """Dominance moves until none applies: a free item into a bin with room, or one or two items of a bin for one or
    two free items of larger total that still fit. Each move fills a bin more and leaves smaller items free."""
    loads = [sum(sizes[i] for i in b) for b in bins]
    moved = True
    while moved and free:
        moved = False
        for k, b in enumerate(bins):
            slack = capacity - loads[k]
            best = None  # (gain, out of bin, in from free)
            for u in range(len(free)):
                su = sizes[free[u]]
                if su <= slack and (best is None or su > best[0]):
                    best = (su, (), (u,))
                for v in range(u + 1, len(free)):
                    sv = su + sizes[free[v]]
                    for x in range(len(b)):
                        sx = sizes[b[x]]
                        for y in range(x + 1, len(b)):
                            g = sv - sx - sizes[b[y]]
                            if 0 < g <= slack and (best is None or g > best[0]):
                                best = (g, (x, y), (u, v))
                        g = sv - sx
                        if 0 < g <= slack and (best is None or g > best[0]):
                            best = (g, (x,), (u, v))
                for x in range(len(b)):
                    sx = sizes[b[x]]
                    g = su - sx
                    if 0 < g <= slack and (best is None or g > best[0]):
                        best = (g, (x,), (u,))
                    for y in range(x + 1, len(b)):
                        g = su - sx - sizes[b[y]]
                        if 0 < g <= slack and (best is None or g > best[0]):
                            best = (g, (x, y), (u,))
            if best is None:
                continue
            gain, out, into = best
            leaving = [b[x] for x in out]
            entering = [free[u] for u in into]
            bins[k] = [i for x, i in enumerate(b) if x not in out] + entering
            free[:] = [i for u, i in enumerate(free) if u not in into] + leaving
            loads[k] += gain
            moved = True
            if not free:
                break


def _kick(bins, free, sizes, capacity, rng):
    """Force a random free item into a random bin, ejecting the bin's items in random order until it fits."""
    u = free.pop(rng.randrange(len(free)))
    b = bins[rng.randrange(len(bins))]
    rng.shuffle(b)
    load = sum(sizes[i] for i in b) + sizes[u]
    while load > capacity:
        x = b.pop()
        free.append(x)
        load -= sizes[x]
    b.append(u)


def pack(sizes, capacity, seed):
    """MBS', then rounds of ejection search: the items of the least-filled bin are free; dominance exchanges and, when
    none applies, a kick move them around until every free item has found a place (one bin fewer) or the rounds of
    this bin are spent."""
    rng = random.Random(seed)
    lower = -(-sum(sizes) // capacity)
    best = _mbs(sizes, capacity, int(EFFORT * NODES))
    rounds = int(EFFORT * ROUNDS)
    while len(best) > lower and rounds > 0:
        bins = [list(b) for b in best]
        bins.sort(key=lambda b: sum(sizes[i] for i in b))
        free = bins.pop(0)
        while free and rounds > 0:
            rounds -= 1
            _exchange(bins, free, sizes, capacity)
            if free:
                _kick(bins, free, sizes, capacity, rng)
        if free:
            break
        best = bins
    out = [0] * len(sizes)
    for k, b in enumerate(best):
        for i in b:
            out[i] = k
    return out
