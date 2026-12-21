# Standard: the best star: every point joined to one centre, the centre chosen so that the cost is least (a line from
# point v to the centre carries v's weight times the rest).
import numpy as np


def span(points, weights, seed):
    P = np.array(points, dtype=float)
    t = np.array(weights, dtype=float)
    D = np.floor(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + 0.5)
    c = int(np.argmin(D @ (t * (t.sum() - t))))
    parent = [c] * len(points)
    parent[0] = -1
    if c != 0:
        parent[c] = 0
    return parent
