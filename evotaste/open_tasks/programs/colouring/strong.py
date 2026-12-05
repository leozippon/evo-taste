# Strong: DSATUR, then the tabu search of Hertz and de Werra for one colour fewer at a time: start from the best
# colouring with the vertices of one colour recoloured at random, and repeatedly make the best recolouring of a vertex
# in conflict that is not tabu (moving a vertex back to a colour it left is tabu for a random tenure that grows with
# the number of conflicts, unless it gives fewer conflicts than ever), until no edge is in conflict; stop when the
# amount of search is spent and return the colouring with the fewest colours found.
import heapq
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
ITERATIONS = 20000  # recolourings, at EFFORT 1


def _dsatur(n, adj):
    out = [-1] * n
    seen = [set() for _ in range(n)]
    free = [len(a) for a in adj]
    heap = [(0, -free[v], v) for v in range(n)]
    heapq.heapify(heap)
    while heap:
        s, f, v = heapq.heappop(heap)
        if out[v] >= 0 or (s, f) != (-len(seen[v]), -free[v]):
            continue
        c = 0
        while c in seen[v]:
            c += 1
        out[v] = c
        for u in adj[v]:
            if out[u] < 0:
                seen[u].add(c)
                free[u] -= 1
                heapq.heappush(heap, (-len(seen[u]), -free[u], u))
    return out


def _tabu(n, k, nbrs, us, vs, col, rng, budget):
    """A colouring of n vertices with k colours from `col`, or None when the budget runs out first."""
    rows = np.arange(n)
    gamma = np.zeros((n, k), np.int64)  # gamma[v, c]: neighbours of v with colour c
    np.add.at(gamma, (us, col[vs]), 1)
    np.add.at(gamma, (vs, col[us]), 1)
    tabu = np.zeros((n, k), np.int64)
    conflicts = int(gamma[rows, col].sum()) // 2
    fewest, it = conflicts, 0
    while conflicts > 0:
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        it += 1
        bad = np.flatnonzero(gamma[rows, col] > 0)
        g = gamma[bad]
        own = col[bad]
        delta = g - g[np.arange(len(bad)), own][:, None]
        delta[np.arange(len(bad)), own] = n * n
        allowed = (tabu[bad] <= it) | (conflicts + delta < fewest)
        delta = np.where(allowed, delta, n * n)
        low = int(delta.min())
        if low >= n * n:
            continue
        options = np.flatnonzero(delta.ravel() == low)
        i, c = divmod(int(options[rng.randrange(len(options))]), k)
        v = bad[i]
        old = col[v]
        col[v] = c
        conflicts += low
        gamma[nbrs[v], old] -= 1
        gamma[nbrs[v], c] += 1
        tabu[v, old] = it + rng.randrange(10) + int(0.6 * len(bad))
        fewest = min(fewest, conflicts)
    return col


def colour(n, edges, seed):
    rng = random.Random(seed)
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    best = _dsatur(n, adj)
    if not edges:
        return best
    nbrs = [np.array(a, np.int64) for a in adj]
    us, vs = np.array(edges, np.int64).T
    budget = [EFFORT * ITERATIONS]
    while budget[0] > 0:
        k = max(best)  # try with one colour fewer: colours 0..k-1, the vertices of colour k recoloured at random
        col = np.array([c if c < k else rng.randrange(k) for c in best], np.int64)
        found = _tabu(n, k, nbrs, us, vs, col, rng, budget)
        if found is None:
            break
        best = found.tolist()
    return best
