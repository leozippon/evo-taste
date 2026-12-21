# Invalid: the greedy's factors with R transposed (columns x rank, a plausible misreading of its shape), so R has the
# wrong number of rows.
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
    return [L.tolist(), R.T.tolist()]
