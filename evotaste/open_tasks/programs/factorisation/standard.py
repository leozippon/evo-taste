# Standard: one row of R after another, each a row of the matrix: the one that, used by every row of the matrix where
# it covers more 1s than 0s not yet covered, covers the most 1s beyond 0s; those rows of L use it.
import numpy as np


def factor(matrix, rank, seed):
    M = np.array(matrix, bool)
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
    return [L.tolist(), R.tolist()]
