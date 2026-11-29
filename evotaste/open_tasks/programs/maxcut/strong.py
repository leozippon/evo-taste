# Strong: the greedy cut, then tabu search over single-vertex flips: flip the non-tabu vertex whose flip adds the most
# (or loses the least), forbid flipping it back for a randomised tenure unless that would beat the best cut, and keep
# the best cut seen.
import random

import numpy as np

EFFORT = 1.0  # scales the number of flips
FLIPS_PER_VERTEX = 25


def cut(n, edges, seed):
    rng = random.Random(seed)
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    side = [-1] * n
    for v in range(n):
        to = [0, 0]
        for u, w in adj[v]:
            if side[u] >= 0:
                to[side[u]] += w
        side[v] = 1 if to[0] >= to[1] else 0
    # gain[v]: what flipping v adds to the cut (its weight to its own side less its weight to the other side)
    gain = np.array([sum(w if side[u] == side[v] else -w for u, w in adj[v]) for v in range(n)], float)
    value = sum(w for u, v, w in edges if side[u] != side[v])
    best, best_side = value, list(side)
    tabu = np.zeros(n)
    tenure = max(1, n // 20)
    for it in range(int(EFFORT * FLIPS_PER_VERTEX * n)):
        allowed = np.where(tabu > it, -np.inf, gain)
        v = int(np.argmax(allowed))
        a = int(np.argmax(gain))
        if value + gain[a] > best or not np.isfinite(allowed[v]):
            v = a
        value += gain[v]
        sv = side[v]
        for u, w in adj[v]:
            gain[u] += -2 * w if side[u] == sv else 2 * w
        gain[v] = -gain[v]
        side[v] = 1 - sv
        tabu[v] = it + tenure + rng.randint(1, 10)
        if value > best:
            best, best_side = value, list(side)
    return best_side
