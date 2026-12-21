# Strong: insertion by ratio, then a descent that repeats three moves while one helps: shorten the tour by 2-opt
# moves, insert places by ratio while they fit, and replace a visited place by an unvisited one of greater prize where
# the tour stays within the budget. Then an iterated search: take a few places or a stretch of the tour out, insert
# places by a slightly perturbed ratio, descend again, and keep the result when it collects at least as much (in a tour
# no longer for an equal prize); the best tour seen is returned. The amount of search is counted in evaluated moves,
# so that it scales with the instance.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 9000  # units of work at EFFORT 1: a step costs 1 + its evaluated pairs / 20000


def _length(D, tour):
    return float(D[tour[:-1], tour[1:]].sum())


def _shorten(D, tour, work):
    while len(tour) > 4:
        T = np.array(tour)
        a, b = T[:-1], T[1:]
        ab = D[a, b]
        delta = D[a][:, a] + D[b][:, b] - ab[:, None] - ab[None, :]
        delta[np.tril_indices(len(a), 1)] = 0
        work[0] += 1 + len(a) ** 2 / 20000
        i, j = np.unravel_index(int(np.argmin(delta)), delta.shape)
        if delta[i, j] > -1e-9:
            break
        tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
    return tour


def _fill(D, prize, tour, left, budget, rng, noise, work):
    length = _length(D, tour)
    while left.any():
        T = np.array(tour)
        cand = np.flatnonzero(left)
        add = D[T[:-1]][:, cand] + D[cand][:, T[1:]].T - D[T[:-1], T[1:]][:, None]
        work[0] += 1 + add.size / 20000
        best = add.min(0)
        ratio = prize[cand] / (np.maximum(best, 0) + 1)
        if noise:
            ratio = ratio * (1 + noise * np.array([rng.random() for _ in cand]))
        ratio[length + best > budget] = -1
        k = int(np.argmax(ratio))
        if ratio[k] < 0:
            break
        tour.insert(int(np.argmin(add[:, k])) + 1, int(cand[k]))
        length += best[k]
        left[cand[k]] = False
    return tour


def _replace(D, prize, tour, left, budget, work):
    """The best exchange of a visited place for an unvisited one of greater prize that keeps the tour within the
    budget (the newcomer at its cheapest place not next to the one it replaces, or in its place); False if none."""
    if len(tour) < 3 or not left.any():
        return False
    T = np.array(tour)
    cand = np.flatnonzero(left)
    length = _length(D, tour)
    k = len(T) - 2
    saving = D[T[:-2], T[1:-1]] + D[T[1:-1], T[2:]] - D[T[:-2], T[2:]]  # removing visit i (position i + 1)
    add = D[T[:-1]][:, cand] + D[cand][:, T[1:]].T - D[T[:-1], T[1:]][:, None]  # inserting after position j
    pos = add.argmin(0)
    best = add.min(0)
    direct = D[T[:-2]][:, cand] + D[cand][:, T[2:]].T - D[T[:-2], T[2:]][:, None]  # in place of visit i
    rows = np.arange(k)[:, None]
    near = (pos[None, :] == rows) | (pos[None, :] == rows + 1)
    cost = np.where(near, direct, np.minimum(best[None, :], direct))
    work[0] += 1 + 3 * cost.size / 20000
    gain = np.where(length - saving[:, None] + cost <= budget, prize[cand][None, :] - prize[T[1:-1]][:, None], 0)
    i, c = np.unravel_index(int(np.argmax(gain)), gain.shape)
    if gain[i, c] <= 0:
        return False
    v, u = int(T[i + 1]), int(cand[c])
    if near[i, c] or direct[i, c] <= best[c]:
        tour[i + 1] = u
    else:
        tour.insert(int(pos[c]) + 1, u)
        tour.remove(v)
    left[u], left[v] = False, True
    return True


def _descend(D, prize, tour, left, budget, rng, noise, work):
    tour = _fill(D, prize, tour, left, budget, rng, noise, work)
    while True:
        tour = _shorten(D, tour, work)
        tour = _fill(D, prize, tour, left, budget, rng, 0, work)
        if not _replace(D, prize, tour, left, budget, work):
            return tour


def route(points, prizes, budget, seed):
    rng = random.Random(seed)
    P = np.array(points, float)
    n = len(P)
    D = np.floor(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + 0.5)
    prize = np.array(prizes, float)
    work = [0]
    left = np.ones(n, bool)
    left[0] = False
    tour = _descend(D, prize, [0, 0], left, budget, rng, 0, work)
    gain, length = prize[tour].sum(), _length(D, tour)
    best, best_gain, best_length = list(tour), gain, length
    while work[0] < EFFORT * WORK and n > 1:
        trial = list(tour)
        inner = len(trial) - 2
        out = []
        if inner:
            if rng.random() < 0.5:  # a stretch of the tour, up to half of it
                r = rng.randint(1, max(1, inner // 2))
                start = rng.randint(1, inner - r + 1)
                out = trial[start:start + r]
            else:
                out = rng.sample(trial[1:-1], rng.randint(1, max(1, min(inner, 2 + inner // 8))))
            gone = set(out)
            trial = [v for v in trial if v not in gone or v == 0]
        trial_left = left.copy()
        trial_left[out] = True
        trial = _descend(D, prize, trial, trial_left, budget, rng, 0.3, work)
        trial_gain, trial_length = prize[trial].sum(), _length(D, trial)
        if trial_gain > gain or (trial_gain == gain and trial_length <= length):
            tour, left, gain, length = trial, trial_left, trial_gain, trial_length
            if gain > best_gain or (gain == best_gain and length < best_length):
                best, best_gain, best_length = list(tour), gain, length
    return [int(v) for v in best[1:-1]]
