import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

TIME_LIMIT = 1.3


def schedule(durations, demands, capacities, predecessors, seed):
    """Time-indexed: x_jt starts activity j at t, within its window under the end of a serial schedule in index order;
    precedence and resources per period, the least end: a MILP within TIME_LIMIT."""
    n, K = len(durations), len(capacities)
    use = np.zeros((sum(durations) + 1, K), dtype=np.int64)
    serial = [0] * n
    for j in range(n):
        t = max([serial[i] + durations[i] for i in predecessors[j]], default=0)
        while (use[t:t + durations[j]] + np.array(demands[j]) > np.array(capacities)).any():
            t += 1
        serial[j] = t
        use[t:t + durations[j]] += np.array(demands[j])
    T = max(serial[j] + durations[j] for j in range(n))
    es, tail, succ = [0] * n, list(durations), [[] for _ in range(n)]
    for j in range(n):
        es[j] = max([es[i] + durations[i] for i in predecessors[j]], default=0)
        for i in predecessors[j]:
            succ[i].append(j)
    for j in reversed(range(n)):
        tail[j] = durations[j] + max([tail[s] for s in succ[j]], default=0)
    window = [range(es[j], T - tail[j] + 1) for j in range(n)]
    col = {}
    for j in range(n):
        for t in window[j]:
            col[j, t] = len(col)
    end = len(col)
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(terms, low, high):
        nonlocal r
        for c, v in terms:
            rows.append(r); cols.append(c); vals.append(v)
        lo.append(low); hi.append(high)
        r += 1

    for j in range(n):
        add([(col[j, t], 1) for t in window[j]], 1, 1)
        add([(col[j, t], t + durations[j]) for t in window[j]] + [(end, -1)], -np.inf, 0)
        for i in predecessors[j]:
            add([(col[j, t], t) for t in window[j]] + [(col[i, t], -t) for t in window[i]], durations[i], np.inf)
    for k in range(K):
        for t in range(T):
            terms = [(col[j, s], demands[j][k]) for j in range(n) if demands[j][k]
                     for s in range(max(window[j].start, t - durations[j] + 1), min(window[j].stop, t + 1))]
            if terms:
                add(terms, -np.inf, capacities[k])
    M = coo_matrix((vals, (rows, cols)), shape=(r, end + 1))
    c = np.zeros(end + 1)
    c[end] = 1
    res = milp(c, constraints=LinearConstraint(M, lo, hi), integrality=np.r_[np.ones(end), 0],
               bounds=Bounds(0, np.r_[np.ones(end), np.inf]), options={"time_limit": TIME_LIMIT})
    if res.x is None:
        return serial
    return [next(t for t in window[j] if res.x[col[j, t]] > 0.5) for j in range(n)]
