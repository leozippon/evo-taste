import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

TIME_LIMIT = 1.3


def cut(n, arcs, seed):
    """x_v removes v, p_v places the kept vertices in an order every kept arc follows: p_v >= p_u + 1 - n (x_u + x_v)
    for every arc, fewest removed: a MILP within TIME_LIMIT."""
    m = len(arcs)
    rows = np.repeat(np.arange(m), 4)
    cols = np.array([[n + u, n + v, u, v] for u, v in arcs]).ravel()
    vals = np.tile([1.0, -1.0, -n, -n], m)
    M = coo_matrix((vals, (rows, cols)), shape=(m, 2 * n))
    res = milp(np.r_[np.ones(n), np.zeros(n)], constraints=LinearConstraint(M, -np.inf, -1),
               integrality=np.r_[np.ones(n), np.zeros(n)], bounds=Bounds(0, np.r_[np.ones(n), np.full(n, n - 1)]),
               options={"time_limit": TIME_LIMIT})
    if res.x is None:
        return list(range(n))
    return [v for v in range(n) if res.x[v] > 0.5]
