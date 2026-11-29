# Strong: greedy by pseudo-utility (value over the weights priced at the dual values of the linear relaxation, as in
# Chu and Beasley), then an iterated drop-and-refill search: drop one to three random items, refill greedily without
# them, accept the result when it is worth no less, and keep the best.
import numpy as np

EFFORT = 1.0  # scales the number of rounds
ROUNDS = 300


def choose(values, weights, capacities, seed):
    from scipy.optimize import linprog

    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    c = np.asarray(capacities, float)
    n = len(v)
    lp = linprog(-v, A_ub=w.T, b_ub=c, bounds=(0, 1), method="highs")
    price = w @ np.maximum(-lp.ineqlin.marginals, 0.0)
    order = np.argsort(-v / (price + 1e-9), kind="stable")

    def fill(x, room, banned):
        for j in order:
            if not x[j] and j not in banned and (w[j] <= room).all():
                x[j] = True
                room -= w[j]

    x, room = np.zeros(n, bool), c.copy()
    fill(x, room, ())
    cur, cur_room, cur_value = x, room, v[x].sum()
    best, best_value = x.copy(), cur_value
    for _ in range(int(EFFORT * ROUNDS)):
        y, y_room = cur.copy(), cur_room.copy()
        taken = np.flatnonzero(y)
        drop = rng.choice(taken, size=min(len(taken), int(rng.integers(1, 4))), replace=False)
        y[drop] = False
        y_room += w[drop].sum(0)
        fill(y, y_room, set(drop.tolist()))
        value = v[y].sum()
        if value >= cur_value:
            cur, cur_room, cur_value = y, y_room, value
            if value > best_value:
                best, best_value = y.copy(), value
    return np.flatnonzero(best).tolist()
