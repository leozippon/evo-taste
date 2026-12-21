# Fixed-charge transport as a MILP: x per cell for the amount, y per cell for opening it, x <= capacity * y; HiGHS
# stopped after 300 nodes.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

def ship(supplies, demands, costs, fixed, seed):
    m, n = len(supplies), len(demands)
    N = m * n
    c = np.r_[np.array(costs, float).ravel(), np.array(fixed, float).ravel()]
    A = lil_matrix((m + n + N, 2 * N))
    lo, hi = [], []
    for i in range(m):
        for j in range(n):
            A[i, i * n + j] = 1
        lo.append(supplies[i]); hi.append(supplies[i])
    for j in range(n):
        for i in range(m):
            A[m + j, i * n + j] = 1
        lo.append(demands[j]); hi.append(demands[j])
    for i in range(m):
        for j in range(n):
            k = i * n + j
            A[m + n + k, k] = 1
            A[m + n + k, N + k] = -min(supplies[i], demands[j])
            lo.append(-np.inf); hi.append(0)
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.r_[np.ones(N), np.ones(N)],
               bounds=Bounds(0, np.r_[np.full(N, np.inf), np.ones(N)]), options={"node_limit": 300})
    x = np.round(res.x[:N]).astype(int).reshape(m, n)
    return x.tolist()
