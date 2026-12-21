# Invalid: every point paired with its nearest other point (a plausible misreading of the task as choosing a partner
# for each point), so most points appear in two pairs and the number of pairs is wrong.
import numpy as np


def pair(points, seed):
    P = np.array(points, float)
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    np.fill_diagonal(D, np.inf)
    return [[i, int(np.argmin(D[i]))] for i in range(len(points))]
