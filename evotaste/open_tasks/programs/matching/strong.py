# Strong: the greedy's pairs (the closest two points not yet paired, again and again), then exchanges: for a point a
# paired with b and one of its ten nearest points c paired with d, the pairs become (a, c) and (b, d) when that is
# shorter, while one is; then, again and again, three pairs near a random point are split and their six points paired
# at random, the exchanges run from them, and the result is kept when it is no longer. The shortest pairs seen are
# returned. The amount of search is counted in exchanges tried.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 2400000  # exchanges tried at EFFORT 1
NEAR = 10


def pair(points, seed):
    rng = random.Random(seed)
    P = np.array(points, float)
    n = len(points)
    Dm = np.floor(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + 0.5)
    ranked = np.argsort(Dm, axis=1, kind="stable")[:, :NEAR + 1].tolist()
    near = [[c for c in row if c != a][:NEAR] for a, row in enumerate(ranked)]  # a point may share its place
    i, j = np.triu_indices(n, 1)
    order = np.argsort(Dm[i, j], kind="stable")
    D = Dm.tolist()
    mate = [-1] * n
    for a, b in zip(i[order].tolist(), j[order].tolist()):
        if mate[a] < 0 and mate[b] < 0:
            mate[a], mate[b] = b, a
    cost = sum(D[a][mate[a]] for a in range(n)) / 2
    work = 0

    def improve(queue):
        nonlocal cost, work
        waiting = set(queue)
        while queue:
            a = queue.pop()
            waiting.discard(a)
            b = mate[a]
            for c in near[a]:
                work += 1
                if c == b:
                    continue
                d = mate[c]
                gain = D[a][b] + D[c][d] - D[a][c] - D[b][d]
                if gain > 1e-9:
                    mate[a], mate[c], mate[b], mate[d] = c, a, d, b
                    cost -= gain
                    for v in (a, b, c, d):
                        if v not in waiting:
                            waiting.add(v)
                            queue.append(v)
                    break

    improve(list(range(n)))
    current, current_cost = list(mate), cost
    best, best_cost = current, cost
    while work < EFFORT * WORK:
        a = rng.randrange(n)
        group = {a, mate[a]}
        for c in rng.sample(near[a], NEAR):
            if len(group) == 6:
                break
            if c not in group:
                group |= {c, mate[c]}
        group = sorted(group)
        cost -= sum(D[v][mate[v]] for v in group) / 2
        rng.shuffle(group)
        for k in range(0, len(group), 2):
            mate[group[k]], mate[group[k + 1]] = group[k + 1], group[k]
        cost += sum(D[v][mate[v]] for v in group) / 2
        work += n // 20
        improve(group)
        if cost <= current_cost + 1e-9:
            current, current_cost = list(mate), cost
            if cost < best_cost - 1e-9:
                best, best_cost = current, cost
        else:
            mate, cost = list(current), current_cost
    return [[a, best[a]] for a in range(n) if a < best[a]]
