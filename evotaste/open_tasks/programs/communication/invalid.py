# Invalid: the best star with point 0 given a parent too (a plausible slip that forgets that point 0 has none): the
# centre's parent is point 0 and point 0's the centre, or point 0 its own if it is the centre.
import numpy as np


def span(points, weights, seed):
    P = np.array(points, dtype=float)
    t = np.array(weights, dtype=float)
    D = np.floor(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + 0.5)
    c = int(np.argmin(D @ (t * (t.sum() - t))))
    parent = [c] * len(points)
    parent[c] = 0
    return parent
