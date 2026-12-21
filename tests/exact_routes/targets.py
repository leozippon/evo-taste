import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

TIME_LIMIT = 1.3


def start(n, edges, thresholds, costs, seed):
    """x_v starts v, a_uv says u counts for v, and places p order the counting: t_v x_v + sum_u a_uv >= t_v,
    p_v - p_u - n a_uv >= 1 - n, cheapest: a MILP within TIME_LIMIT."""
    arcs = [(u, v) for u, v in edges] + [(v, u) for u, v in edges]
    m = len(arcs)
    rows, cols, vals = [], [], []
    for v in range(n):  # columns: x (n), a (m), p (n)
        rows.append(v); cols.append(v); vals.append(thresholds[v])
    for e, (u, v) in enumerate(arcs):
        rows += [v, n + e, n + e, n + e]
        cols += [n + e, n + m + v, n + m + u, n + e]
        vals += [1, 1, -1, -n]
    M = coo_matrix((vals, (rows, cols)), shape=(n + m, 2 * n + m))
    lo = np.r_[thresholds, np.full(m, 1 - n)]
    res = milp(np.r_[costs, np.zeros(m + n)], constraints=LinearConstraint(M, lo, np.inf),
               integrality=np.r_[np.ones(n + m), np.zeros(n)], bounds=Bounds(0, np.r_[np.ones(n + m), np.full(n, n)]),
               options={"time_limit": TIME_LIMIT})
    if res.x is None:
        return list(range(n))
    return [v for v in range(n) if res.x[v] > 0.5]
