# Boolean factorisation by alternating between the two factors, each row of one found best over all 2^rank subsets
# of the other's rows, from starts on random rows of the matrix.
import numpy as np

def _subsets(F):
    """F: k x m 0/1. Returns 2^k x m: OR of the rows in each subset."""
    k, m = F.shape
    out = np.zeros((1 << k, m), dtype=np.int32)
    for S in range(1, 1 << k):
        low = S & -S
        out[S] = out[S ^ low] | F[low.bit_length() - 1]
    return out

def _bits(k):
    return ((np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int32)

def _best(F, M):
    """F: k x m factor rows, M: rows x m. Best subset per row of M: returns rows x k, total error."""
    PS = _subsets(F)  # 2^k x m
    err = PS.sum(1)[None, :] + M.sum(1)[:, None] - 2 * M @ PS.T  # rows x 2^k
    choice = err.argmin(1)
    return _bits(F.shape[0])[choice], int(err[np.arange(len(M)), choice].sum())

def factor(matrix, rank, seed):
    M = np.array(matrix, dtype=np.int32)
    r, c = M.shape
    rng = np.random.default_rng(seed)
    best = (None, None, 10 ** 9)
    budget = 400 if rank <= 8 else 120
    it = 0
    while it < budget:
        # start: rank random rows of M as R
        R = M[rng.choice(r, rank, replace=False)].copy()
        last = None
        for _ in range(30):
            it += 1
            L, _ = _best(R, M)
            Rt, e = _best(L.T, M.T)
            R = Rt.T
            if e == last:
                break
            last = e
        if e < best[2]:
            best = (L, R, e)
    L, R, _ = best
    return [L.tolist(), R.tolist()]
