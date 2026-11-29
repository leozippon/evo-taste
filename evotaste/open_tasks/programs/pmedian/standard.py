# Standard: greedy addition, each time the point whose addition lowers the cost the most.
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
    return chosen
