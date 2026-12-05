# Strong: the best of the apparent tardiness cost rule over several look-ahead parameters, then an iterated local
# search: a descent that applies the best move of one job to another position (all moves evaluated at once from the
# completion times), random moves as kicks, and the best order kept.
import numpy as np

EFFORT = 1.0  # scales the number of kicks
KICKS = 300


def _atc(p, d, w, k):
    mean = p.mean()
    left = np.ones(len(p), bool)
    now, order = 0, []
    for _ in range(len(p)):
        prio = np.where(left, w / p * np.exp(-np.maximum(0, d - p - now) / (k * mean)), -1.0)
        j = int(np.argmax(prio))
        left[j] = False
        order.append(j)
        now += p[j]
    return np.array(order)


def _cost(s, p, d, w):
    return int((w[s] * np.maximum(0, np.cumsum(p[s]) - d[s])).sum())


def _descend(s, p, d, w):
    """Best-improvement descent over moves of one job from position i to position j."""
    n = len(s)
    idx = np.arange(n)
    while True:
        ps, ds, ws = p[s], d[s], w[s]
        c = np.cumsum(ps)
        t = np.maximum(0, c - ds)
        # e[i, k]: the change of job k's cost when it runs p_i earlier; f[i, k]: when it runs p_i later
        e = ws * (np.maximum(0, c[None, :] - ps[:, None] - ds[None, :]) - t[None, :])
        f = ws * (np.maximum(0, c[None, :] + ps[:, None] - ds[None, :]) - t[None, :])
        ce = np.cumsum(e, axis=1)
        cf = np.cumsum(f, axis=1)
        diag_e = ce[idx, idx]
        # forward (j > i): jobs i+1..j earlier, job i finishes at c[j]
        fwd = ce - diag_e[:, None] + ws[:, None] * (np.maximum(0, c[None, :] - ds[:, None]) - t[:, None])
        # backward (j < i): jobs j..i-1 later, job i finishes at c[j] - ps[j] + ps[i]
        before = np.concatenate(([0], cf[idx[1:], idx[1:] - 1]))  # cf[i, i-1]
        cfm = np.concatenate((np.zeros((n, 1)), cf[:, :-1]), axis=1)  # cf[i, j-1]
        bwd = before[:, None] - cfm + ws[:, None] * (np.maximum(0, (c - ps)[None, :] + ps[:, None] - ds[:, None])
                                                     - t[:, None])
        delta = np.where(idx[None, :] > idx[:, None], fwd, np.where(idx[None, :] < idx[:, None], bwd, 0))
        m = int(np.argmin(delta))
        if delta.flat[m] >= 0:
            return s
        i, j = divmod(m, n)
        s = np.insert(np.delete(s, i), j, s[i])


def sequence(durations, due, weights, seed):
    rng = np.random.default_rng(seed)
    p, d, w = (np.asarray(x, np.int64) for x in (durations, due, weights))
    n = len(p)
    if n < 2:
        return list(range(n))
    start = min((_atc(p, d, w, k) for k in (0.5, 1.0, 2.0, 3.0)), key=lambda s: _cost(s, p, d, w))
    cur = _descend(start, p, d, w)
    cur_cost = _cost(cur, p, d, w)
    best, best_cost = cur, cur_cost
    for _ in range(int(EFFORT * KICKS)):
        if best_cost == 0:
            break
        s = cur.copy()
        for _ in range(3):  # kick: move three random jobs to random positions
            i, j = rng.integers(n, size=2)
            s = np.insert(np.delete(s, i), j, s[i])
        s = _descend(s, p, d, w)
        cost = _cost(s, p, d, w)
        if cost <= cur_cost:
            cur, cur_cost = s, cost
            if cost < best_cost:
                best, best_cost = s, cost
    return best.tolist()
