# Strong: barycentre sweeps, then sifting: in each layer in turn, every vertex is moved to the place in its layer where
# it crosses the fewest edges, counted from the crossings of each pair of the layer's vertices with both neighbouring
# layers, while a pass over all layers removes a crossing; then an iterated search: shuffle a short stretch of a
# layer, sift it and its neighbouring layers again, and keep the result when it crosses no more; the drawing with the
# fewest crossings seen is returned. The amount of search is counted in evaluated places, so that it scales with the
# instance.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 50000  # units of work at EFFORT 1: a sifted vertex counts 1 + its layer's size / 50


class _Drawing:
    def __init__(self, layers, edges):
        self.layers = layers
        self.L = len(layers)
        self.up = [[[] for _ in range(w)] for w in layers]
        self.down = [[[] for _ in range(w)] for w in layers]
        for l, u, v in edges:
            self.down[l][u].append(v)
            self.up[l + 1][v].append(u)
        self.order = [list(range(w)) for w in layers]
        self.work = 0

    def pos(self, l):
        p = np.empty(self.layers[l], int)
        p[self.order[l]] = np.arange(self.layers[l])
        return p

    def total(self, first=0, last=None):
        """The crossings between layers l and l + 1 for l from first to last (all by default)."""
        out = 0
        for l in range(first, self.L - 1 if last is None else last + 1):
            pu, pv = self.pos(l), self.pos(l + 1)
            a = np.array([pu[u] for u in range(self.layers[l]) for v in self.down[l][u]])
            b = np.array([pv[v] for u in range(self.layers[l]) for v in self.down[l][u]])
            if len(a):
                out += int(((a[:, None] - a[None, :]) * (b[:, None] - b[None, :]) < 0).sum()) // 2
        return out

    def matrix(self, l):
        """C[u, v]: the crossings of the edges of u and of v with both neighbouring layers when u is left of v."""
        w = self.layers[l]
        C = np.zeros((w, w))
        for near, k in ((self.up, l - 1), (self.down, l + 1)):
            if not 0 <= k < self.L:
                continue
            p = self.pos(k)
            H = np.zeros((w, self.layers[k]))
            for u in range(w):
                for x in near[l][u]:
                    H[u, p[x]] += 1
            below = np.cumsum(H, axis=1) - H  # neighbours of v left of each position
            C += H @ below.T
        self.work += 1 + w * w / 50
        return C

    def sift(self, l, rng):
        """Each vertex of layer l, in random order, to its best place; returns the crossings removed."""
        C = self.matrix(l)
        gained = 0
        for u in rng.sample(range(self.layers[l]), self.layers[l]):
            row = self.order[l]
            at = row.index(u)
            rest = np.array(row[:at] + row[at + 1:], int)
            cost = C[u, rest].sum() + np.concatenate([[0], np.cumsum(C[rest, u] - C[u, rest])])
            k = int(np.argmin(cost))
            if cost[k] < cost[at] - 1e-9:
                gained += cost[at] - cost[k]
                row.pop(at)
                row.insert(k, u)
            self.work += 1 + len(rest) / 50
        return gained

    def descend(self, rng, layers=None):
        """Sift the given layers (all by default), down and up, while that removes a crossing."""
        layers = list(range(self.L)) if layers is None else layers
        while True:
            gained = sum(self.sift(l, rng) for l in [*layers, *layers[-2::-1]])
            if gained < 0.5:
                return


def arrange(layers, edges, seed):
    rng = random.Random(seed)
    g = _Drawing(layers, edges)
    best, best_count = [list(r) for r in g.order], g.total()
    for _ in range(4):  # barycentre sweeps down and up
        for sweep, near, step in ((range(1, g.L), g.up, -1), (range(g.L - 2, -1, -1), g.down, 1)):
            for l in sweep:
                p, q = g.pos(l), g.pos(l + step)
                key = {v: (sum(q[x] for x in near[l][v]) / len(near[l][v]) if near[l][v] else p[v], p[v])
                       for v in g.order[l]}
                g.order[l].sort(key=lambda v: key[v])
            count = g.total()
            if count < best_count:
                best, best_count = [list(r) for r in g.order], count
    g.order = [list(r) for r in best]
    g.descend(rng)
    current, count = [list(r) for r in g.order], g.total()
    best, best_count = [list(r) for r in current], count
    while g.work < EFFORT * WORK:
        l = rng.randrange(g.L)
        row = list(g.order[l])
        k = min(len(row), rng.randint(2, 6))
        i = rng.randint(0, len(row) - k)
        window = row[i:i + k]
        rng.shuffle(window)
        row[i:i + k] = window
        before = g.total(max(0, l - 2), min(g.L - 2, l + 1))  # the gaps that sifting layers l - 1 to l + 1 can change
        g.order[l] = row
        g.descend(rng, list(range(max(0, l - 1), min(g.L, l + 2))))
        trial = count - before + g.total(max(0, l - 2), min(g.L - 2, l + 1))
        if trial <= count:
            current, count = [list(r) for r in g.order], trial
            if count < best_count:
                best, best_count = [list(r) for r in current], count
        else:
            g.order = [list(r) for r in current]
    return best
