# Standard: the circles from the largest, each put where it touches two placed circles (or one, beside it) without
# overlapping any, at the place that makes the square holding the placed circles smallest, on ties the nearest to the
# centre of that square.
import numpy as np


def pack(radii, seed):
    r = np.array(radii, float)
    n = len(r)
    order = sorted(range(n), key=lambda i: (-radii[i], i))
    xy = np.zeros((n, 2))
    placed = [order[0]]
    for i in order[1:]:
        P, R, ri = xy[placed], r[placed], r[i]
        reach = R + ri
        cands = [P + reach[:, None] * np.array(u) for u in ((1, 0), (-1, 0), (0, 1), (0, -1))]  # beside one circle
        a, b = np.triu_indices(len(placed), 1)
        if len(a):  # touching two circles: the intersections of the circles of radius reach around their centres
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
        side = (hi - lo).max(1)
        centre = (hi + lo) / 2
        near = np.hypot(*(C - centre).T)
        k = np.lexsort((near, np.round(side, 9)))[0]
        xy[i] = C[k]
        placed.append(i)
    return xy.tolist()
