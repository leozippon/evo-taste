import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

TIME_LIMIT = 1.3


def match(ab, ac, bc, seed):
    """The n^3 binary triples, each index once in each place: a MILP within TIME_LIMIT."""
    A, B, C = (np.array(m, float) for m in (ab, ac, bc))
    n = len(ab)
    cost = (A[:, :, None] + B[:, None, :] + C[None, :, :]).ravel()
    i, j, k = np.unravel_index(np.arange(n ** 3), (n, n, n))
    M = coo_matrix((np.ones(3 * n ** 3), (np.r_[i, n + j, 2 * n + k], np.tile(np.arange(n ** 3), 3))),
                   shape=(3 * n, n ** 3))
    res = milp(cost, constraints=LinearConstraint(M, 1, 1), integrality=np.ones(n ** 3), bounds=Bounds(0, 1),
               options={"time_limit": TIME_LIMIT})
    if res.x is None:
        return [[t, t, t] for t in range(n)]
    return [[int(i[s]), int(j[s]), int(k[s])] for s in np.flatnonzero(res.x > 0.5)]
