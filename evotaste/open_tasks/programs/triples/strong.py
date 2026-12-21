# Strong: the cheapest triple of free items again and again, then a descent over three large moves, each an
# assignment problem solved in full: keep the pairs of the first and second kinds and give them the best items of the
# third, or keep the first and third and choose the second, or keep the second and third and choose the first; the
# moves repeat while one lowers the cost. Then an iterated search: a few triples near one another (by the cost of
# exchanging their items) have the items of one kind dealt among them at random, the descent runs again, and the result
# is kept when it costs no more. The cheapest triples seen are returned. The amount of search is counted in assignment
# problems solved, weighted by (n^2 + 1000) / 10000.
import random

import numpy as np
from scipy.optimize import linear_sum_assignment

EFFORT = 1.0  # scales the amount of search
WORK = 2000  # assignment problems at EFFORT 1, one weighing (n^2 + 1000) / 10000


def match(ab, ac, bc, seed):
    rng = random.Random(seed)
    A, B, C = (np.array(m, dtype=np.int64) for m in (ab, ac, bc))
    n = len(ab)
    cost = A[:, :, None] + B[:, None, :] + C[None, :, :]
    I, J, K = np.unravel_index(np.argsort(cost, axis=None, kind="stable"), cost.shape)
    del cost
    free = [np.ones(n, bool) for _ in range(3)]
    j_of, k_of = np.zeros(n, int), np.zeros(n, int)  # triple i is [i, j_of[i], k_of[i]]
    found, start = 0, 0
    while found < n:
        part = slice(start, start + 65536)
        for t in np.flatnonzero(free[0][I[part]] & free[1][J[part]] & free[2][K[part]]) + start:
            i, j, k = I[t], J[t], K[t]
            if free[0][i] and free[1][j] and free[2][k]:
                free[0][i] = free[1][j] = free[2][k] = False
                j_of[i], k_of[i] = j, k
                found += 1
        start += 65536
    del I, J, K
    rows = np.arange(n)
    work = 0
    weight = (n * n + 1000) / 10000

    def total(j_of, k_of):
        return int(A[rows, j_of].sum() + B[rows, k_of].sum() + C[j_of, k_of].sum())

    def descend(j_of, k_of):
        nonlocal work
        current = total(j_of, k_of)
        stale = 0
        move = 0
        while stale < 3 and work < EFFORT * WORK:
            work += weight
            if move == 0:  # pairs (i, j) kept: the third kind
                _, k_of = linear_sum_assignment(B + C[j_of, :])
            elif move == 1:  # pairs (i, k) kept: the second kind
                _, j_of = linear_sum_assignment(A + C[:, k_of].T)
            else:  # pairs (j, k) kept, pair p being (j_of[p], k_of[p]): the first kind
                _, p = linear_sum_assignment((A[:, j_of] + B[:, k_of]))
                j_of, k_of = j_of[p], k_of[p]
            now = total(j_of, k_of)
            stale = 0 if now < current else stale + 1
            current = min(current, now)
            move = (move + 1) % 3
        return j_of, k_of, current

    j_of, k_of, best_total = descend(j_of, k_of)
    best = (j_of.copy(), k_of.copy())
    current_total = best_total
    while work < EFFORT * WORK:
        size = rng.randint(3, min(8, n))
        centre = rng.randrange(n)
        near = np.argsort(A[centre, j_of] + B[centre, k_of] + A[:, j_of[centre]] + B[:, k_of[centre]], kind="stable")
        chosen = near[:size]
        new_j, new_k = j_of.copy(), k_of.copy()
        dealt = rng.sample(list(chosen), size)
        if rng.random() < 0.5:
            new_j[chosen] = j_of[dealt]
        else:
            new_k[chosen] = k_of[dealt]
        new_j, new_k, now = descend(new_j, new_k)
        if now <= current_total:
            j_of, k_of, current_total = new_j, new_k, now
            if now < best_total:
                best, best_total = (j_of.copy(), k_of.copy()), now
    return [[i, int(best[0][i]), int(best[1][i])] for i in range(n)]
