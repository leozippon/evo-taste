# Strong: greedy opening, then a descent by the best of three moves while one lowers the cost: open a facility, close
# one, or open one and close another (all evaluated at once from every customer's cheapest and second-cheapest open
# facility, as Whitaker proposed for interchanges); inside an iterated search that opens and closes a few random
# facilities, descends, and keeps the result when it costs no more; the cheapest solution seen is returned. The amount
# of search is counted in evaluated cost-matrix cells, so that it scales with the instance.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 85_000_000  # cost-matrix cells evaluated at EFFORT 1, each facility looked at counting 160 more


class _State:
    def __init__(self, f, C):
        self.f, self.C = f, C
        self.m, self.n = C.shape
        self.work = 0

    def load(self, is_open):
        self.is_open = is_open.copy()
        sub = np.where(is_open[:, None], self.C, np.inf)
        two = np.argsort(sub, axis=0, kind="stable")[:2]
        self.near = two[0]
        cols = np.arange(self.n)
        self.d1 = sub[two[0], cols]
        self.d2 = sub[two[1], cols] if is_open.sum() > 1 else np.full(self.n, np.inf)
        self.cost = self.f[is_open].sum() + self.d1.sum()
        self.work += self.m * self.n

    def best_move(self):
        """(change in cost, facility opened or -1, facility closed or -1) of the best move."""
        f, C, d1, d2, near, is_open = self.f, self.C, self.d1, self.d2, self.near, self.is_open
        m, n = self.m, self.n
        closer = np.minimum(C, d1[None, :]) - d1[None, :]  # change for each customer if i opens
        add = f + closer.sum(1)
        add[is_open] = np.inf
        best = (float(add.min()), int(add.argmin()), -1)
        opened = np.flatnonzero(is_open)
        if len(opened) > 1:
            drop = -f + np.bincount(near, weights=d2 - d1, minlength=m)
            drop[~is_open] = np.inf
            if drop.min() < best[0]:
                best = (float(drop.min()), -1, int(drop.argmin()))
            for i in np.flatnonzero(~is_open):
                extra = np.bincount(near, weights=np.minimum(C[i], d2) - np.minimum(C[i], d1), minlength=m)[opened]
                k = int(extra.argmin())
                delta = f[i] - f[opened[k]] + closer[i].sum() + extra[k]
                if delta < best[0]:
                    best = (float(delta), int(i), int(opened[k]))
        self.work += 3 * m * (n + 160)
        return best

    def descend(self, limit):
        while self.work < limit:
            delta, i, k = self.best_move()
            if not delta < -1e-9:
                return
            is_open = self.is_open.copy()
            if i >= 0:
                is_open[i] = True
            if k >= 0:
                is_open[k] = False
            self.load(is_open)


def serve(opening, costs, seed):
    rng = random.Random(seed)
    f, C = np.array(opening, float), np.array(costs, float)
    m, n = C.shape
    chosen = [int(np.argmin(f + C.sum(1)))]
    d = C[chosen[0]].copy()
    while True:
        gain = np.maximum(d[None, :] - C, 0).sum(1) - f
        gain[chosen] = -np.inf
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            break
        chosen.append(i)
        d = np.minimum(d, C[i])
    is_open = np.zeros(m, bool)
    is_open[chosen] = True
    state = _State(f, C)
    limit = EFFORT * WORK
    state.load(is_open)
    state.descend(limit)
    current, current_cost = state.is_open.copy(), state.cost
    best, best_cost = current.copy(), current_cost
    while state.work < limit:
        trial = current.copy()
        for _ in range(rng.randint(1, 3)):
            i = rng.randrange(m)
            if not (trial[i] and trial.sum() == 1):
                trial[i] = not trial[i]
        state.load(trial)
        state.descend(limit)
        if state.cost <= current_cost + 1e-9:
            current, current_cost = state.is_open.copy(), state.cost
            if current_cost < best_cost - 1e-9:
                best, best_cost = current.copy(), current_cost
    sub = np.where(best[:, None], C, np.inf)
    return np.argmin(sub, axis=0).tolist()
