import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix


def fill(grid, seed):
    """As many cells filled as a MILP finds in 1.5 s: x[r, c, s] for each empty cell and each symbol free in its row and
    column, at most one per cell, per row and symbol, per column and symbol."""
    n = len(grid)
    in_row = [set(v for v in row if v >= 0) for row in grid]
    in_col = [set(grid[r][c] for r in range(n) if grid[r][c] >= 0) for c in range(n)]
    var = [(r, c, s) for r in range(n) for c in range(n) if grid[r][c] < 0
           for s in range(n) if s not in in_row[r] and s not in in_col[c]]
    rows, cols = [], []
    for k, (r, c, s) in enumerate(var):
        for con in (r * n + c, n * n + r * n + s, 2 * n * n + c * n + s):
            rows.append(con); cols.append(k)
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(3 * n * n, len(var))).tocsr()
    res = milp(-np.ones(len(var)), constraints=LinearConstraint(A, 0, 1), integrality=np.ones(len(var)),
               bounds=Bounds(0, 1), options={"time_limit": 1.3})
    out = [row[:] for row in grid]
    if res.x is not None:
        for k in np.flatnonzero(res.x > 0.5):
            r, c, s = var[k]
            out[r][c] = s
    return out
