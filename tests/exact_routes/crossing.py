import itertools
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

TIME_LIMIT = 1.3


def arrange(layers, edges, seed):
    """y per pair of a layer (the first left of the second) with transitivity, c per pair of edges between two layers
    that cross: the fewest crossings, a MILP within TIME_LIMIT."""
    index = {}
    for l, w in enumerate(layers):
        for a, b in itertools.combinations(range(w), 2):
            index[l, a, b] = len(index)

    def left(l, a, b):  # (column, sign): the term that is 1 when a is left of b
        return (index[l, a, b], 1) if a < b else (index[l, b, a], -1)

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for l, w in enumerate(layers):
        for a, b, c in itertools.combinations(range(w), 3):  # 0 <= y_ab + y_bc - y_ac <= 1
            rows += [r] * 3; cols += [index[l, a, b], index[l, b, c], index[l, a, c]]; vals += [1, 1, -1]
            lo.append(0); hi.append(1); r += 1
    nvar = len(index)
    by_layer = {}
    for l, u, v in edges:
        by_layer.setdefault(l, []).append((u, v))
    for l, es in by_layer.items():
        for (u1, v1), (u2, v2) in itertools.combinations(es, 2):
            if u1 == u2 or v1 == v2:
                continue
            (cu, su), (cv, sv) = left(l, u1, u2), left(l + 1, v1, v2)
            # crossing when exactly one of "u1 left of u2", "v1 left of v2" holds: c >= |x_u - x_v|
            for sign in (1, -1):  # c - sign (x_u - x_v) >= 0, with x = y or 1 - y
                const = sign * ((0 if su > 0 else 1) - (0 if sv > 0 else 1))
                rows += [r] * 3; cols += [nvar, cu, cv]; vals += [1, -sign * su, sign * sv]
                lo.append(const); hi.append(np.inf); r += 1
            nvar += 1
    M = coo_matrix((vals, (rows, cols)), shape=(r, nvar))
    c = np.r_[np.zeros(len(index)), np.ones(nvar - len(index))]
    res = milp(c, constraints=LinearConstraint(M, lo, hi), integrality=np.ones(nvar), bounds=Bounds(0, 1),
               options={"time_limit": TIME_LIMIT})
    if res.x is None:
        return [list(range(w)) for w in layers]
    order = []
    for l, w in enumerate(layers):
        before = [sum(1 for b in range(w) if b != a and
                      (res.x[index[l, a, b]] > 0.5 if a < b else res.x[index[l, b, a]] < 0.5)) for a in range(w)]
        order.append(sorted(range(w), key=lambda a: -before[a]))
    return order
