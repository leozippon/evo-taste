# Strong: best insertion, then an iterated local search: a descent that applies the best move of one row to another
# position (all moves evaluated at once from cumulative sums), random moves as kicks, and the best order kept.
import numpy as np

EFFORT = 1.0  # scales the number of kicks
KICKS = 300


def _descend(s, d):
    """Best-improvement descent over moves of one row from position i to position j; d[x, y] = a[x, y] - a[y, x]."""
    n = len(s)
    idx = np.arange(n)
    upper = idx[None, :] > idx[:, None]
    while True:
        g = d[np.ix_(s, s)]
        c = np.cumsum(g, axis=1)
        diag = c[idx, idx]
        # forward (j > i): the row passes those at positions i+1..j, each pair turns round: gain -(c[i, j] - c[i, i])
        # backward (j < i): it passes those at positions j..i-1: gain c[i, i-1] - c[i, j-1]
        before = np.concatenate(([0], c[idx[1:], idx[1:] - 1]))
        cm = np.concatenate((np.zeros((n, 1), c.dtype), c[:, :-1]), axis=1)
        gain = np.where(upper, diag[:, None] - c, np.where(upper.T, before[:, None] - cm, 0))
        m = int(np.argmax(gain))
        if gain.flat[m] <= 0:
            return s
        i, j = divmod(m, n)
        s = np.insert(np.delete(s, i), j, s[i])


def _insertion(a):
    s = []
    for x in range(len(a)):
        gains = np.concatenate(([0], np.cumsum(a[s, x] - a[x, s]))) + a[x, s].sum()
        s.insert(int(np.argmax(gains)), x)
    return np.array(s)


def _value(s, a):
    return int(np.triu(a[np.ix_(s, s)], 1).sum())


def order(matrix, seed):
    rng = np.random.default_rng(seed)
    a = np.asarray(matrix, np.int64)
    n = len(a)
    if n < 2:
        return list(range(n))
    d = a - a.T
    cur = _descend(_insertion(a), d)
    cur_value = _value(cur, a)
    best, best_value = cur, cur_value
    for _ in range(int(EFFORT * KICKS)):
        s = cur.copy()
        for _ in range(4):  # kick: move four random rows to random positions
            i, j = rng.integers(n, size=2)
            s = np.insert(np.delete(s, i), j, s[i])
        s = _descend(s, d)
        v = _value(s, a)
        if v >= cur_value:
            cur, cur_value = s, v
            if v > best_value:
                best, best_value = s, v
    return best.tolist()
