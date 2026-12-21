# Strong: the circles from the largest, each where it touches placed circles and keeps their square smallest; then the
# square is shrunk: the layout is scaled into a square a little smaller, and the overlaps and the parts outside the
# square, squared and summed, are minimised by L-BFGS; when they vanish, the layout is spread by the least factor that
# removes what overlap remains and kept if its square is smaller, and the next square is smaller by a larger step;
# otherwise the step is halved, and once it is small, two circles of different radii exchange places before the next
# try. The smallest square seen is returned. The amount of search is counted in evaluations of the overlaps, weighted
# by the number of pairs of circles.
import random

import numpy as np
from scipy.optimize import minimize

EFFORT = 1.0  # scales the amount of search
WORK = 6500  # evaluations at EFFORT 1, an evaluation counting 1 + the number of circles squared / 1000


def _greedy(r):
    n = len(r)
    order = sorted(range(n), key=lambda i: (-r[i], i))
    xy = np.zeros((n, 2))
    placed = [order[0]]
    for i in order[1:]:
        P, R, ri = xy[placed], r[placed], r[i]
        reach = R + ri
        cands = [P + reach[:, None] * np.array(u) for u in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        a, b = np.triu_indices(len(placed), 1)
        if len(a):
            d = P[b] - P[a]
            dist = np.hypot(d[:, 0], d[:, 1])
            ok = (dist > 0) & (dist <= reach[a] + reach[b]) & (dist >= np.abs(reach[a] - reach[b]))
            a, b, d, dist = a[ok], b[ok], d[ok], dist[ok]
            along = (reach[a] ** 2 - reach[b] ** 2 + dist ** 2) / (2 * dist)
            h = np.sqrt(np.maximum(reach[a] ** 2 - along ** 2, 0))
            mid = P[a] + d * (along / dist)[:, None]
            perp = np.stack([-d[:, 1], d[:, 0]], 1) / dist[:, None]
            cands += [mid + perp * h[:, None], mid - perp * h[:, None]]
        C = np.vstack(cands)
        gap = np.hypot(C[:, None, 0] - P[None, :, 0], C[:, None, 1] - P[None, :, 1]) - reach[None, :]
        C = C[(gap >= -1e-9).all(1)]
        lo = np.minimum((P - R[:, None]).min(0), C - ri)
        hi = np.maximum((P + R[:, None]).max(0), C + ri)
        near = np.hypot(*(C - (hi + lo) / 2).T)
        xy[i] = C[np.lexsort((near, np.round((hi - lo).max(1), 9)))[0]]
        placed.append(i)
    return xy


def _side(xy, r):
    return max((xy[:, 0] + r).max() - (xy[:, 0] - r).min(), (xy[:, 1] + r).max() - (xy[:, 1] - r).min())


def _spread(xy, r):
    """The layout scaled about its centre by the least factor at which no two circles overlap."""
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    np.fill_diagonal(d, np.inf)
    factor = max(1.0, ((r[:, None] + r[None, :]) / d).max() * (1 + 1e-12))
    centre = xy.mean(0)
    return centre + (xy - centre) * factor


def _fit(xy, r, S, work):
    """Minimise the squared overlaps and parts outside [0, S]^2 from xy; returns the layout and what is left."""
    n = len(r)
    rr = r[:, None] + r[None, :]

    def energy(z):
        p = z.reshape(n, 2)
        d = p[:, None, :] - p[None, :, :]
        dist = np.sqrt((d ** 2).sum(-1))
        np.fill_diagonal(dist, 1.0)
        over = np.maximum(0.0, rr - dist)
        np.fill_diagonal(over, 0.0)
        low = np.maximum(0.0, r[:, None] - p)
        high = np.maximum(0.0, p + r[:, None] - S)
        e = 0.5 * (over ** 2).sum() + (low ** 2).sum() + (high ** 2).sum()
        g = -2 * ((over / dist)[:, :, None] * d).sum(1) - 2 * low + 2 * high
        work[0] += 1 + n * n / 1000
        return e, g.ravel()

    res = minimize(energy, xy.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-16, "gtol": 1e-12})
    return res.x.reshape(n, 2), res.fun


def pack(radii, seed):
    rng = random.Random(seed)
    r = np.array(radii, float)
    n = len(r)
    xy = _greedy(r)
    if n < 2:
        return xy.tolist()
    xy -= (xy - r[:, None]).min(0)
    best, best_side = xy.copy(), _side(xy, r)
    work = [0]
    step, current = 0.02, xy.copy()
    while work[0] < EFFORT * WORK:
        S = best_side * (1 - step)
        start = current * (S / best_side)
        if step < 0.002:  # stuck: two circles of different radii exchange places
            i, j = rng.sample(range(n), 2)
            if r[i] != r[j]:
                start[[i, j]] = start[[j, i]]
            step = 0.01
        layout, left = _fit(start, r, S, work)
        if left < 1e-9:
            layout = _spread(layout, r)
            side = _side(layout, r)
            if side < best_side:
                layout -= (layout - r[:, None]).min(0)
                best, best_side, current = layout.copy(), side, layout
                step = min(0.05, step * 1.5)
                continue
        step /= 2
    return best.tolist()
