# Invalid: greedy addition that returns the chosen centres' coordinates instead of their indices (a plausible
# misreading of what to return).
import numpy as np


def centres(points, p, seed):
    xy = np.asarray(points, float)
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    nearest = np.full(len(xy), np.inf)
    chosen = []
    for _ in range(p):
        cost = np.minimum(nearest[:, None], dist).sum(0)
        cost[chosen] = np.inf
        c = int(np.argmin(cost))
        chosen.append(c)
        nearest = np.minimum(nearest, dist[:, c])
    return [points[c] for c in chosen]
