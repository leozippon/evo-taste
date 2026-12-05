# Standard: the regret heuristic of Martello and Toth: repeatedly give the job with the largest difference between its
# best and second-best agent with room (by a desirability measure) to its best one; run with four measures (cost,
# cost per resource, resource, resource per capacity), keep the cheapest valid assignment, then move single jobs to a
# cheaper agent with room.
import numpy as np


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


def assign(costs, resources, capacities, seed):
    C, R = np.array(costs, float), np.array(resources, float)
    cap = np.array(capacities, float)
    m, n = C.shape
    best, best_cost = None, np.inf
    for key in (C, C / R, R, R / np.maximum(cap, 1)[:, None]):
        agent = _regret(C, R, cap, key)
        if agent is not None and C[agent, np.arange(n)].sum() < best_cost:
            best, best_cost = agent, C[agent, np.arange(n)].sum()
    agent = best
    left = cap - np.bincount(agent, weights=R[agent, np.arange(n)], minlength=m)
    for j in range(n):
        a = agent[j]
        options = np.flatnonzero((R[:, j] <= left) & (C[:, j] < C[a, j]))
        if len(options):
            i = options[np.argmin(C[options, j])]
            left[a] += R[a, j]
            left[i] -= R[i, j]
            agent[j] = i
    return [int(i) for i in agent]
