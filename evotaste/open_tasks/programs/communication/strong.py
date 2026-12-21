# Strong: the best star (every point joined to the centre that costs least), then a descent over moves that take a
# line out and join the two parts by the best other line: with the tree's distances between all points at hand, the
# cost of joining part S by its point u to point q of the rest is W_rest * D_S(u) + W_S * W_rest * |uq| +
# W_S * D_rest(q), where W is a part's weight and D_X(u) the weighted distance from u to the points of part X within
# it, so every choice of u and q is weighed at once. The lines are tried in random order while one move helps. Then an
# iterated search: a random part is joined elsewhere by a line to one of the ten nearest points outside it, the descent
# runs again, and the result is kept when it costs no more. The cheapest tree seen is returned. The amount of search is
# counted in lines tried, weighted by (n^2 + 5000) / 10000.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 12000  # lines tried at EFFORT 1, one weighing (n^2 + 5000) / 10000


def span(points, weights, seed):
    rng = random.Random(seed)
    P = np.array(points, dtype=float)
    t = np.array(weights, dtype=float)
    n = len(points)
    D = np.floor(np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + 0.5)
    W = t.sum()
    near = np.argsort(D, axis=1, kind="stable")[:, 1:11]
    c = int(np.argmin(D @ (t * (W - t))))
    adj = [set() for _ in range(n)]
    for v in range(n):
        if v != c:
            adj[v].add(c)
            adj[c].add(v)

    def walk(adj):
        """The tree rooted at 0: parent, the depth-first order, each point's place in it and its subtree's size."""
        parent, order, stack = [-1] * n, [], [0]
        seen = [False] * n
        seen[0] = True
        while stack:
            v = stack.pop()
            order.append(v)
            for u in adj[v]:
                if not seen[u]:
                    seen[u] = True
                    parent[u] = v
                    stack.append(u)
        place = [0] * n
        for i, v in enumerate(order):
            place[v] = i
        size = [1] * n
        for v in reversed(order[1:]):
            size[parent[v]] += size[v]
        return parent, order, place, size

    def distances(parent, order, place, size):
        """The tree's distances between all points, rows and columns in depth-first order."""
        T = np.zeros((n, n))
        for v in order[1:]:  # the root's row: each point's distance from point 0
            T[0, place[v]] = T[0, place[parent[v]]] + D[v, parent[v]]
        for v in order[1:]:  # a point's row from its parent's: farther from the rest, nearer to its own subtree
            i, p, w = place[v], place[parent[v]], D[v, parent[v]]
            T[i] = T[p] + w
            T[i, i:i + size[v]] -= 2 * w
        return T

    def cost(parent, order):
        below = t.copy()
        total = 0.0
        for v in reversed(order[1:]):
            total += D[v, parent[v]] * below[v] * (W - below[v])
            below[parent[v]] += below[v]
        return total

    work = 0
    weight = (n * n + 5000) / 10000

    def descend(adj):
        nonlocal work
        while work < EFFORT * WORK:
            parent, order, place, size = walk(adj)
            T = distances(parent, order, place, size)
            to = t[order]
            Do = D[np.ix_(order, order)]
            full = T @ to
            improved = False
            for v in rng.sample(order[1:], n - 1):
                work += weight
                a, b = place[v], place[v] + size[v]
                rest = np.r_[0:a, b:n]
                WS = to[a:b].sum()
                WR = W - WS
                DS = T[a:b, a:b] @ to[a:b]
                DR = full[rest] - T[rest, a:b] @ to[a:b]
                f = WR * DS[:, None] + WS * WR * Do[a:b][:, rest] + WS * DR[None, :]
                now = f[0, np.searchsorted(rest, place[parent[v]])]
                k = int(np.argmin(f))
                if f.flat[k] < now - 1e-9:
                    u, q = order[a + k // len(rest)], order[rest[k % len(rest)]]
                    adj[v].discard(parent[v])
                    adj[parent[v]].discard(v)
                    adj[u].add(q)
                    adj[q].add(u)
                    improved = True
                    break
                if work >= EFFORT * WORK:
                    break
            if not improved:
                break
        parent, order, place, size = walk(adj)
        return parent, cost(parent, order)

    parent, current = descend(adj)
    best, best_cost = list(parent), current
    while work < EFFORT * WORK:
        saved = [set(s) for s in adj]
        order_parent, order, place, size = walk(adj)
        v = rng.randrange(1, n)
        inside = set(order[place[v]:place[v] + size[v]])
        outside = [int(q) for q in near[v] if q not in inside]
        if not outside:
            continue
        q = rng.choice(outside)
        adj[v].discard(order_parent[v])
        adj[order_parent[v]].discard(v)
        adj[v].add(q)
        adj[q].add(v)
        work += weight
        parent, now = descend(adj)
        if now <= current:
            current = now
            if now < best_cost:
                best, best_cost = list(parent), now
        else:
            adj = saved
    return best
