# Standard: the shortest spanning tree of the points (Prim), every point given the power to reach its farthest
# neighbour in the tree, so every tree line works both ways.
import numpy as np


def transmit(points, seed):
    P = np.array(points, dtype=np.int64)
    n = len(points)
    D = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    inside = np.zeros(n, bool)
    inside[0] = True
    best, link = D[0].copy(), np.zeros(n, int)
    power = [0] * n
    for _ in range(n - 1):
        u = int(np.argmin(np.where(inside, np.iinfo(np.int64).max, best)))
        v = int(link[u])
        power[u] = max(power[u], int(D[u, v]))
        power[v] = max(power[v], int(D[u, v]))
        inside[u] = True
        closer = D[u] < best
        best = np.where(closer, D[u], best)
        link = np.where(closer, u, link)
    return power
