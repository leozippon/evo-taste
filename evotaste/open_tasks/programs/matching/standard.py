# Standard: the closest two points not yet paired form a pair, again and again.
import numpy as np


def pair(points, seed):
    P = np.array(points, float)
    n = len(points)
    D = np.floor(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + 0.5)
    i, j = np.triu_indices(n, 1)
    order = np.argsort(D[i, j], kind="stable")
    paired = [False] * n
    pairs = []
    for a, b in zip(i[order].tolist(), j[order].tolist()):
        if not paired[a] and not paired[b]:
            paired[a] = paired[b] = True
            pairs.append([a, b])
            if len(pairs) == n // 2:
                break
    return pairs
