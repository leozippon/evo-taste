# Strong: the regret heuristic of Martello and Toth (four desirability measures, the cheapest kept), then an iterated
# search: descend by the best move of one job to another agent with room or the best exchange of two jobs' agents
# that both agents' capacities allow, while one lowers the cost; then take a few random jobs out, give each back to an
# agent with room (the cheapest or, at random, any), descend again, and keep the result when it costs no more; keep
# the cheapest assignment seen. The amount of search is counted in descent steps, weighted by the jobs' number.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 2800  # descent steps (each the scan of every move and exchange) at EFFORT 1, a step of n jobs counting
# 0.2 + n^2 / 20000


def _regret(C, R, cap, key):
    m, n = C.shape
    agent = np.full(n, -1)
    left = cap.copy()
    free = np.ones(n, bool)
    for _ in range(n):
        fits = R <= left[:, None]
        k = np.where(fits, key, np.inf)
        k[:, ~free] = np.inf
        two = np.partition(k[:, free], 1, axis=0)[:2] if m > 1 else np.vstack([k[:, free], np.full(free.sum(), np.inf)])
        if np.isinf(two[0]).any():
            return None
        regret = np.full(n, -np.inf)
        regret[free] = np.where(np.isinf(two[1]), np.inf, two[1] - two[0])
        j = int(np.argmax(regret))
        i = int(np.argmin(k[:, j]))
        agent[j] = i
        left[i] -= R[i, j]
        free[j] = False
    return agent


def _descend(C, R, cap, agent, load, work):
    m, n = C.shape
    cols = np.arange(n)
    while True:
        work[0] += 0.2 + n * n / 20000
        # the best move of one job to another agent with room
        delta = C - C[agent, cols]
        delta[(load[:, None] + R > cap[:, None])] = np.inf
        delta[agent, cols] = np.inf
        i, j = np.unravel_index(int(np.argmin(delta)), delta.shape)
        if delta[i, j] < 0:
            load[agent[j]] -= R[agent[j], j]
            load[i] += R[i, j]
            agent[j] = i
            continue
        # the best exchange of two jobs' agents: job j to agent[l], job l to agent[j]
        A, B = C[agent], R[agent]  # A[j, l] = C[agent[j], l]
        ca, ra = A[cols, cols], B[cols, cols]
        d = A + A.T - ca[:, None] - ca[None, :]
        fits = load[agent][:, None] - ra[:, None] + B <= cap[agent][:, None]  # agent[j] takes l instead of j
        d[~(fits & fits.T) | (agent[:, None] == agent[None, :])] = np.inf
        j, l = np.unravel_index(int(np.argmin(d)), d.shape)
        if not d[j, l] < 0:
            return agent, load
        a, b = agent[j], agent[l]
        load[a] += R[a, l] - R[a, j]
        load[b] += R[b, j] - R[b, l]
        agent[j], agent[l] = b, a


def assign(costs, resources, capacities, seed):
    rng = random.Random(seed)
    C, R = np.array(costs, float), np.array(resources, float)
    cap = np.array(capacities, float)
    m, n = C.shape
    cols = np.arange(n)
    best, best_cost = None, np.inf
    for key in (C, C / R, R, R / np.maximum(cap, 1)[:, None]):
        agent = _regret(C, R, cap, key)
        if agent is not None and C[agent, cols].sum() < best_cost:
            best, best_cost = agent, C[agent, cols].sum()
    load = np.bincount(best, weights=R[best, cols], minlength=m)
    work = [0]
    agent, load = _descend(C, R, cap, best.copy(), load, work)
    cost = C[agent, cols].sum()
    best, best_cost = agent.copy(), cost
    while work[0] < EFFORT * WORK:
        trial, trial_load = agent.copy(), load.copy()
        out = rng.sample(range(n), rng.randint(2, max(3, n // 20)))
        for j in out:
            trial_load[trial[j]] -= R[trial[j], j]
        for j in out:
            room = np.flatnonzero(trial_load + R[:, j] <= cap)
            if not len(room):
                work[0] += 0.2
                break
            i = room[rng.randrange(len(room))] if rng.random() < 0.5 else room[np.argmin(C[room, j])]
            trial[j] = i
            trial_load[i] += R[i, j]
        else:
            trial, trial_load = _descend(C, R, cap, trial, trial_load, work)
            trial_cost = C[trial, cols].sum()
            if trial_cost <= cost:
                agent, load, cost = trial, trial_load, trial_cost
                if cost < best_cost:
                    best, best_cost = agent.copy(), cost
    return [int(i) for i in best]
