import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

TIME_LIMIT = 1.3


def design(levels, size, interactions, seed):
    """x[r, i, a] sets factor i of row r to level a, z[r, p] says row r covers interaction p (at most both its
    levels), y[p] that some row does; the most weight covered: a MILP within TIME_LIMIT."""
    k, m = len(levels), len(interactions)
    start = np.r_[0, np.cumsum(levels)]  # x[r, i, a] at r * start[k] + start[i] + a
    nx = size * start[k]
    nz = size * m
    rows, cols, vals, lo, hi = [], [], [], [], []

    def row(entries, low, high):
        for c, v in entries:
            rows.append(len(lo))
            cols.append(c)
            vals.append(v)
        lo.append(low)
        hi.append(high)

    for r in range(size):
        for i in range(k):
            row([(r * start[k] + start[i] + a, 1) for a in range(levels[i])], 1, 1)
        for p, (i, a, j, b, _) in enumerate(interactions):
            z = nx + r * m + p
            row([(z, 1), (r * start[k] + start[i] + a, -1)], -np.inf, 0)
            row([(z, 1), (r * start[k] + start[j] + b, -1)], -np.inf, 0)
    for p in range(m):
        row([(nx + nz + p, 1)] + [(nx + r * m + p, -1) for r in range(size)], -np.inf, 0)
    A = coo_matrix((vals, (rows, cols)), shape=(len(lo), nx + nz + m))
    cost = np.r_[np.zeros(nx + nz), [-w for *_, w in interactions]]
    res = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=np.r_[np.ones(nx), np.zeros(nz + m)],
               bounds=Bounds(0, 1), options={"time_limit": TIME_LIMIT})
    if res.x is None:
        return [[0] * k for _ in range(size)]
    x = res.x[:nx].reshape(size, start[k])
    return [[int(np.argmax(x[r, start[i]:start[i + 1]])) for i in range(k)] for r in range(size)]
