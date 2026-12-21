# Strong: the greedy's factors (one row of R after another, each the row of the matrix that covers the most 1s beyond
# 0s not yet covered), then single bits: with the counts C = L R of each cell's covering pairs, the change in the cells
# that differ is found for flipping every bit of L and R at once, and the best flip is made while it helps; once none
# does, either one factor is built afresh (a random row of the matrix as its row of R, used by the rows of L where
# it covers more 1s than 0s not covered by the others) or a few random bits flip, and the search descends again,
# keeping the result when no more cells differ. The factors with the fewest cells differing seen are returned. The
# amount of search is counted in evaluations of all flips, weighted by the size of the matrix and the rank.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 2100  # evaluations at EFFORT 1, one counting (rows * columns * rank + 10000) / 100000


def _greedy(M, rank):
    r, c = M.shape
    L, R = np.zeros((r, rank), int), np.zeros((rank, c), int)
    covered = np.zeros((r, c), bool)
    candidates = np.unique(M, axis=0).astype(int)
    for t in range(rank):
        gain = (M & ~covered).astype(int) @ candidates.T - (~M & ~covered).astype(int) @ candidates.T
        total = np.maximum(gain, 0).sum(0)
        best = int(np.argmax(total))
        if total[best] <= 0:
            break
        L[:, t] = gain[:, best] > 0
        R[t] = candidates[best]
        covered |= np.outer(L[:, t], R[t]).astype(bool)
    return L, R


def factor(matrix, rank, seed):
    rng = random.Random(seed)
    M = np.array(matrix, bool)
    r, c = M.shape
    sign = 1 - 2 * M.astype(int)  # the change in the cells that differ when a cell turns from 0 to 1
    L, R = _greedy(M, rank)
    C = L @ R
    work = 0

    def wrong():
        return int(((C > 0) != M).sum())

    def flips():
        """The change for flipping each bit of L (rows x rank) and of R (rank x columns)."""
        nonlocal work
        work += (r * c * rank + 10000) / 100000
        on, off = (C == 0) * sign, (C == 1) * -sign
        dL = np.where(L == 0, on @ R.T, off @ R.T)
        dR = np.where(R == 0, L.T @ on, L.T @ off)
        return dL, dR

    def flip(which, i, j):
        nonlocal C
        if which == 0:
            step = 1 - 2 * L[i, j]
            L[i, j] += step
            C[i] += step * R[j]
        else:
            step = 1 - 2 * R[i, j]
            R[i, j] += step
            C[:, j] += step * L[:, i]

    def descend():
        while work < EFFORT * WORK:
            dL, dR = flips()
            a, b = int(np.argmin(dL)), int(np.argmin(dR))
            if min(dL.flat[a], dR.flat[b]) >= 0:
                return
            if dL.flat[a] <= dR.flat[b]:
                flip(0, *divmod(a, rank))
            else:
                flip(1, *divmod(b, c))

    def rebuild():
        """Factor t afresh: a random row of the matrix as R's row t, used by the rows of L where it helps most."""
        nonlocal C
        t = rng.randrange(rank)
        C -= np.outer(L[:, t], R[t])
        R[t] = M[rng.randrange(r)]
        free = C == 0
        L[:, t] = (M & free).astype(int) @ R[t] > (~M & free).astype(int) @ R[t]
        C += np.outer(L[:, t], R[t])

    descend()
    current, current_wrong = (L.copy(), R.copy()), wrong()
    best, best_wrong = current, current_wrong
    while work < EFFORT * WORK:
        if rng.random() < 0.5:
            rebuild()
        else:
            for _ in range(rng.randint(2, 6)):
                if rng.random() < r / (r + c):
                    flip(0, rng.randrange(r), rng.randrange(rank))
                else:
                    flip(1, rng.randrange(rank), rng.randrange(c))
        descend()
        now = wrong()
        if now <= current_wrong:
            current, current_wrong = (L.copy(), R.copy()), now
            if now < best_wrong:
                best, best_wrong = current, now
        else:
            L, R = current[0].copy(), current[1].copy()
            C = L @ R
    return [best[0].tolist(), best[1].tolist()]
