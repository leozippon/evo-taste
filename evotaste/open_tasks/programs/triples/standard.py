# Standard: the cheapest triple of free items, again and again (all n^3 triples sorted by cost, ties by index).
import numpy as np


def match(ab, ac, bc, seed):
    A, B, C = (np.array(m, dtype=np.int64) for m in (ab, ac, bc))
    n = len(ab)
    cost = A[:, :, None] + B[:, None, :] + C[None, :, :]
    I, J, K = np.unravel_index(np.argsort(cost, axis=None, kind="stable"), cost.shape)
    free = [np.ones(n, bool) for _ in range(3)]
    out, start = [], 0
    while len(out) < n:
        part = slice(start, start + 65536)
        for t in np.flatnonzero(free[0][I[part]] & free[1][J[part]] & free[2][K[part]]) + start:
            i, j, k = I[t], J[t], K[t]
            if free[0][i] and free[1][j] and free[2][k]:
                free[0][i] = free[1][j] = free[2][k] = False
                out.append([int(i), int(j), int(k)])
        start += 65536
    return out
