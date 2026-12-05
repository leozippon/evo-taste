# Strong: pairwise exchange from facility i at location i, then Taillard's robust tabu search: each step the best
# exchange of two facilities' locations that does not put both back where they were within a random tenure, unless it
# beats the best assignment found; the best assignment kept.
import numpy as np

EFFORT = 1.0  # scales the number of steps
STEPS = 8000


def _half_delta(a2, a, b, p):
    """Half the change of the cost when facilities r and s exchange locations, for every pair (r, s)."""
    bp = b[p[:, None], p]
    m = a @ bp
    dm = m.diagonal()
    delta = m + m.T
    delta -= dm[:, None]
    delta -= dm
    delta += a2 * bp
    return delta


def locate(flow, distance, seed):
    rng = np.random.default_rng(seed)
    a = np.asarray(flow, float)
    b = np.asarray(distance, float)
    a2 = 2 * a
    n = len(a)
    if n < 3:
        return list(range(n))
    p = np.arange(n)
    while True:  # pairwise exchange
        delta = _half_delta(a2, a, b, p)
        r, s = divmod(int(delta.argmin()), n)
        if delta[r, s] >= 0:
            break
        p[r], p[s] = p[s], p[r]
    half = float((a * b[p[:, None], p]).sum()) / 2  # half the cost (pairs counted once)
    best, best_half = p.copy(), half
    tabu = np.zeros((n, n))  # tabu[i, k]: the step until which facility i may not return to location k
    lower = np.tri(n, dtype=bool)
    for step in range(int(EFFORT * STEPS)):
        delta = _half_delta(a2, a, b, p)
        back = tabu[:, p] > step  # back[r, s]: facility r may not go to the location of s
        barred = back & back.T
        barred &= delta >= best_half - half - 0.25  # unless the exchange beats the best assignment
        barred |= lower
        delta[barred] = np.inf
        r, s = divmod(int(delta.argmin()), n)
        if not np.isfinite(delta[r, s]):
            continue
        tenure = rng.integers(int(0.9 * n), int(1.1 * n) + 2)
        tabu[r, p[r]] = step + tenure
        tabu[s, p[s]] = step + tenure
        p[r], p[s] = p[s], p[r]
        half += delta[r, s]
        if half < best_half - 0.25:
            best, best_half = p.copy(), half
    return best.tolist()
