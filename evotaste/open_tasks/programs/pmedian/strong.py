# Strong: greedy addition, then the interchange of Teitz and Bart (the best swap of a centre for a non-centre while one
# lowers the cost, each swap evaluated from every point's nearest and second-nearest centre), then kicks that swap
# random centres for random points and interchange again, keeping the best set.
import numpy as np

EFFORT = 1.0  # scales the number of kicks
KICKS = 6


def _greedy(dist, p):
    nearest = np.full(len(dist), np.inf)
    chosen = []
    for _ in range(p):
        cost = np.minimum(nearest[:, None], dist).sum(0)
        cost[chosen] = np.inf
        c = int(np.argmin(cost))
        chosen.append(c)
        nearest = np.minimum(nearest, dist[:, c])
    return chosen


def _interchange(dist, med):
    n, p = len(dist), len(med)
    rows = np.arange(n)
    while True:
        sub = dist[:, med]
        two = np.argsort(sub, axis=1, kind="stable")[:, :2]
        near, d1, d2 = two[:, 0], sub[rows, two[:, 0]], sub[rows, two[:, 1]]
        out = np.ones(n, bool)
        out[med] = False
        best = (-1e-9, None, None)
        for u in np.flatnonzero(out):
            du = dist[:, u]
            closer = du < d1
            gain = (du - d1)[closer].sum()
            far = ~closer
            extra = np.bincount(near[far], weights=(np.minimum(d2, du) - d1)[far], minlength=p)
            k = int(np.argmin(extra))
            if gain + extra[k] < best[0]:
                best = (gain + extra[k], k, int(u))
        if best[1] is None:
            return med, float(d1.sum())
        med[best[1]] = best[2]


def centres(points, p, seed):
    rng = np.random.default_rng(seed)
    xy = np.asarray(points, float)
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    if p == 1:
        return [int(np.argmin(dist.sum(0)))]
    best, best_cost = _interchange(dist, _greedy(dist, p))
    for _ in range(int(EFFORT * KICKS)):
        med = list(best)
        others = np.setdiff1d(np.arange(len(xy)), med)
        for k, u in zip(rng.choice(p, size=2, replace=False), rng.choice(others, size=2, replace=False)):
            med[k] = int(u)
        med, cost = _interchange(dist, med)
        if cost < best_cost - 1e-9:
            best, best_cost = med, cost
    return best
