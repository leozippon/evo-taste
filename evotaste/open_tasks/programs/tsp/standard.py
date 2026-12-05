# Standard: the nearest-neighbour tour: from the first point, always go to the nearest point not yet visited.
import numpy as np


def tour(points, seed):
    xy = np.asarray(points, float)
    n = len(xy)
    left = np.ones(n, bool)
    left[0] = False
    order = [0]
    for _ in range(n - 1):
        d = np.hypot(*(xy - xy[order[-1]]).T)
        d[~left] = np.inf
        b = int(np.argmin(d))
        order.append(b)
        left[b] = False
    return order
