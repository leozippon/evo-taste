import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

TIME_LIMIT = 1.3
K = 12


def route(points, prizes, budget, seed):
    """Arcs from the depot to every place and back and from each place to its K nearest; x per arc, y per place, MTZ
    orders: the most prize in a tour within the budget, a MILP within TIME_LIMIT."""
    P = np.array(points, float)
    n = len(P)
    D = np.floor(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + 0.5)
    arcs = {(0, j) for j in range(1, n)} | {(j, 0) for j in range(1, n)}
    for i in range(1, n):
        arcs |= {(i, int(j)) for j in np.argsort(D[i] + np.eye(n)[i] * 1e9)[:K] if j != 0}
    arcs = sorted(arcs)
    m = len(arcs)
    # columns: x (m), y (n, y_0 unused), u (n)
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for v in range(n):  # out(v) = in(v) = y_v for places; at the depot out = in <= 1
        outs = [e for e, (a, _) in enumerate(arcs) if a == v]
        ins = [e for e, (_, b) in enumerate(arcs) if b == v]
        if v == 0:
            rows += [r] * len(outs); cols += outs; vals += [1] * len(outs); lo.append(0); hi.append(1); r += 1
            rows += [r] * (len(outs) + len(ins)); cols += outs + ins; vals += [1] * len(outs) + [-1] * len(ins)
            lo.append(0); hi.append(0); r += 1
        else:
            for group in (outs, ins):
                rows += [r] * (len(group) + 1); cols += group + [m + v]; vals += [1] * len(group) + [-1]
                lo.append(0); hi.append(0); r += 1
    rows += [r] * m; cols += list(range(m)); vals += [D[a, b] for a, b in arcs]; lo.append(0); hi.append(budget)
    r += 1
    for e, (a, b) in enumerate(arcs):  # u_a - u_b + (n - 1) x_ab <= n - 2 between places
        if a and b:
            rows += [r, r, r]; cols += [m + n + a, m + n + b, e]; vals += [1, -1, n - 1]
            lo.append(-np.inf); hi.append(n - 2); r += 1
    M = coo_matrix((vals, (rows, cols)), shape=(r, m + 2 * n))
    c = np.r_[np.zeros(m), -np.array(prizes, float), np.zeros(n)]
    res = milp(c, constraints=LinearConstraint(M, lo, hi), integrality=np.r_[np.ones(m + n), np.zeros(n)],
               bounds=Bounds(np.r_[np.zeros(m + n), np.ones(n)], np.r_[np.ones(m + n), np.full(n, n - 1)]),
               options={"time_limit": TIME_LIMIT})
    if res.x is None:
        return []
    nxt = {a: b for e, (a, b) in enumerate(arcs) if res.x[e] > 0.5}
    tour, v = [], nxt.get(0, 0)
    while v != 0 and len(tour) < n:
        tour.append(v)
        v = nxt[v]
    return tour
