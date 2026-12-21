import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

TIME_LIMIT = 1.3
K = 10


def transmit(points, seed):
    """Arcs to each point's K nearest and the spanning tree's lines both ways; y per arc, power p_i >= D_ij y_ij, and
    two flows of n - 1 units on the chosen arcs, out of point 0 and into it: a MILP within TIME_LIMIT."""
    P = np.array(points, dtype=np.int64)
    n = len(P)
    D = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    arcs = {(i, int(j)) for i in range(n) for j in np.argsort(D[i] + np.eye(n, dtype=np.int64)[i] * 10 ** 12)[:K]}
    inside, best, link = np.zeros(n, bool), D[0].astype(float), np.zeros(n, int)
    inside[0] = True
    for _ in range(n - 1):
        u = int(np.argmin(np.where(inside, np.inf, best)))
        arcs |= {(u, int(link[u])), (int(link[u]), u)}
        inside[u] = True
        closer = D[u] < best
        best, link = np.where(closer, D[u], best), np.where(closer, u, link)
    arcs = sorted(arcs)
    m = len(arcs)
    a = np.array([x for x, _ in arcs]); b = np.array([y for _, y in arcs])
    # columns: y (m), p (n), f (m), g (m)
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for e in range(m):  # p_a - D y >= 0; f, g <= (n - 1) y
        rows += [r, r, r + 1, r + 1, r + 2, r + 2]
        cols += [m + a[e], e, m + n + e, e, 2 * m + n + e, e]
        vals += [1, -D[a[e], b[e]], 1, -(n - 1), 1, -(n - 1)]
        lo += [0, -np.inf, -np.inf]; hi += [np.inf, 0, 0]
        r += 3
    for v in range(n):  # f: out - in = n - 1 at 0, -1 elsewhere; g the other way round
        for base, sign in ((m + n, 1), (2 * m + n, -1)):
            for e in np.flatnonzero(a == v):
                rows.append(r); cols.append(base + e); vals.append(sign)
            for e in np.flatnonzero(b == v):
                rows.append(r); cols.append(base + e); vals.append(-sign)
            target = (n - 1) if v == 0 else -1
            lo.append(target); hi.append(target)
            r += 1
    M = coo_matrix((vals, (rows, cols)), shape=(r, 3 * m + n))
    c = np.r_[np.zeros(m), np.ones(n), np.zeros(2 * m)]
    res = milp(c, constraints=LinearConstraint(M, lo, hi), integrality=np.r_[np.ones(m), np.zeros(n + 2 * m)],
               bounds=Bounds(0, np.r_[np.ones(m), np.full(n + 2 * m, np.inf)]), options={"time_limit": TIME_LIMIT})
    power = [0] * n
    if res.x is None:
        return [int(D[i].max()) for i in range(n)]
    for e in np.flatnonzero(res.x[:m] > 0.5):
        power[a[e]] = max(power[a[e]], int(D[a[e], b[e]]))
    return power
