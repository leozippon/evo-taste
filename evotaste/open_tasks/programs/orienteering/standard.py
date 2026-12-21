# Standard: insertion by ratio: repeatedly insert, at the place in the tour where it lengthens the tour least, the
# unvisited place with the greatest prize per added length among those that still fit the budget.
import numpy as np


def route(points, prizes, budget, seed):
    P = np.array(points, float)
    D = np.floor(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + 0.5)
    prize = np.array(prizes, float)
    tour, length = [0, 0], 0.0
    left = np.ones(len(P), bool)
    left[0] = False
    while left.any():
        T = np.array(tour)
        cand = np.flatnonzero(left)
        add = D[T[:-1]][:, cand] + D[cand][:, T[1:]].T - D[T[:-1], T[1:]][:, None]
        best = add.min(0)
        ratio = np.where(length + best <= budget, prize[cand] / (np.maximum(best, 0) + 1), -1)
        k = int(np.argmax(ratio))
        if ratio[k] < 0:
            break
        tour.insert(int(np.argmin(add[:, k])) + 1, int(cand[k]))
        length += best[k]
        left[cand[k]] = False
    return tour[1:-1]
