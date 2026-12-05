# Strong: the nearest-neighbour tour, improved by 2-opt and Or-opt moves (a segment of one to three points moved,
# either way round, between two other points) over each point's nearest neighbours and nearest point in each quadrant,
# with don't-look bits, until no move shortens the tour; then an iterated search: exchange two consecutive stretches of
# the tour (a double bridge, mostly within a short window at a random place), improve again from the points it
# touched, and keep the result when it is no longer; the shortest tour seen is returned. The amount of search is
# counted in evaluated moves, so that it scales with the instance.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 4_200_000  # move evaluations, at EFFORT 1
NEIGHBOURS = 8
STRETCH = 50  # the double bridge's stretches lie within this many consecutive points


class _Tour:
    def __init__(self, dist, near, order):
        self.d, self.near, self.n = dist, near, len(order)
        self.t = list(order)
        self.pos = [0] * self.n
        for i, v in enumerate(self.t):
            self.pos[v] = i
        self.work = 0

    def length(self):
        t, d = self.t, self.d
        return sum(d[a][b] for a, b in zip(t, t[1:] + t[:1]))

    def succ(self, v):
        return self.t[(self.pos[v] + 1) % self.n]

    def pred(self, v):
        return self.t[self.pos[v] - 1]

    def reverse(self, a, b):
        """Reverse the stretch of the tour from a forward to b (or, equivalently, the rest of the tour)."""
        n, t, pos = self.n, self.t, self.pos
        i, j = pos[a], pos[b]
        size = (j - i) % n + 1
        if 2 * size > n:
            i, j, size = (j + 1) % n, (i - 1) % n, n - size
        self.work += size // 2
        for _ in range(size // 2):
            x, y = t[i], t[j]
            t[i], t[j] = y, x
            pos[x], pos[y] = j, i
            i, j = (i + 1) % n, (j - 1) % n

    def two_opt(self, a):
        d = self.d
        for forward in (True, False):
            b = self.succ(a) if forward else self.pred(a)
            dab = d[a][b]
            for c in self.near[a]:
                self.work += 1
                gain = dab - d[a][c]
                if gain <= 0:
                    break
                e = self.succ(c) if forward else self.pred(c)
                if c == b or e == a:
                    continue
                if gain + d[c][e] - d[b][e] > 1e-9:
                    if forward:
                        self.reverse(b, c)
                    else:
                        self.reverse(c, b)
                    return (a, b, c, e)
        return None

    def or_opt(self, a):
        d, n = self.d, self.n
        for size in (1, 2, 3):
            seg = [self.t[(self.pos[a] + k) % n] for k in range(size)]
            p, q = self.pred(seg[0]), self.succ(seg[-1])
            if q in seg or p in seg or p == q:
                continue
            removed = d[p][seg[0]] + d[seg[-1]][q] - d[p][q]
            for end in (seg[0], seg[-1]):
                for c in self.near[end]:
                    if d[end][c] >= removed:  # a new edge longer than all that is saved: no gain (neighbours sorted)
                        break
                    if c in seg:
                        continue
                    for e in (self.succ(c), self.pred(c)):
                        self.work += 1
                        if e in seg:
                            continue
                        first, last = (seg[0], seg[-1]) if (d[c][seg[0]] + d[seg[-1]][e] <=
                                                             d[c][seg[-1]] + d[seg[0]][e]) else (seg[-1], seg[0])
                        added = d[c][first] + d[last][e] - d[c][e]
                        if added < removed - 1e-9:
                            self.move(seg, c, e, first)
                            return (p, q, c, e, seg[0], seg[-1])
        return None

    def move(self, seg, c, e, first):
        out = set(seg)
        rest = [v for v in self.t if v not in out]
        i = rest.index(c)
        j = rest.index(e)
        piece = seg if first == seg[0] else seg[::-1]
        if (i + 1) % len(rest) == j:  # c then e along the rest: c, piece, e
            new = rest[:i + 1] + piece + rest[i + 1:]
        else:  # e then c: e, reversed piece order so that c is next to `first`
            new = rest[:j + 1] + piece[::-1] + rest[j + 1:]
        self.t = new
        for k, v in enumerate(new):
            self.pos[v] = k
        self.work += self.n

    def improve(self, active, limit):
        queue = list(active)
        flagged = set(queue)
        while queue and self.work < limit:
            a = queue.pop()
            flagged.discard(a)
            touched = self.two_opt(a) or self.or_opt(a)
            if touched:
                for v in touched:
                    if v not in flagged:
                        flagged.add(v)
                        queue.append(v)
                if a not in flagged:
                    flagged.add(a)
                    queue.append(a)

    def double_bridge(self, rng):
        """Exchange two consecutive stretches of the tour (A B C becomes A C B), within STRETCH points of a random
        place or, one time in four, anywhere; returns the points whose neighbours changed."""
        n = self.n
        i = rng.randrange(n)
        w = n - 2 if rng.random() < 0.25 else min(STRETCH, n - 2)
        x, y, z = sorted(rng.sample(range(1, w + 1), 3))
        idx = [(i + k) % n for k in range(z + 1)]
        part = [self.t[k] for k in idx]
        after = self.t[(i + z + 1) % n]
        new = part[:x + 1] + part[y + 1:z + 1] + part[x + 1:y + 1]
        for k, v in zip(idx, new):
            self.t[k] = v
            self.pos[v] = k
        self.work += z
        return [part[x], part[x + 1], part[y], part[y + 1], part[z], after]


def _candidates(xy, D):
    """Each point's NEIGHBOURS nearest points and the nearest point in each quadrant around it (so that clustered
    points also have candidates in other clusters), nearest first."""
    n = len(xy)
    order = np.argsort(D, axis=1, kind="stable")
    out = []
    for i in range(n):
        dx, dy = xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1]
        pick = set([j for j in order[i, :NEIGHBOURS + 1].tolist() if j != i][:NEIGHBOURS])  # a twin may sort first
        for mask in ((dx > 0) & (dy >= 0), (dx <= 0) & (dy > 0), (dx < 0) & (dy <= 0), (dx >= 0) & (dy < 0)):
            mask[i] = False
            if mask.any():
                pick.add(int(np.flatnonzero(mask)[np.argmin(D[i, mask])]))
        out.append(sorted(pick, key=lambda j: (D[i, j], j)))
    return out


def tour(points, seed):
    rng = random.Random(seed)
    xy = np.asarray(points, float)
    n = len(xy)
    if n <= 4:
        return list(range(n))
    D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    near = _candidates(xy, D)
    dist = D.tolist()
    left = np.ones(n, bool)
    left[0] = False
    order = [0]
    for _ in range(n - 1):
        row = np.where(left, D[order[-1]], np.inf)
        b = int(np.argmin(row))
        order.append(b)
        left[b] = False
    state = _Tour(dist, near, order)
    limit = EFFORT * WORK
    state.improve(range(n), limit)
    current, current_len = list(state.t), state.length()
    best, best_len = list(current), current_len
    while state.work < limit:
        touched = state.double_bridge(rng)
        state.improve(touched, limit)
        length = state.length()
        state.work += n + 800
        if length <= current_len + 1e-9:
            current, current_len = list(state.t), length
            if length < best_len - 1e-9:
                best, best_len = list(current), length
        else:
            state.t = list(current)
            for k, v in enumerate(state.t):
                state.pos[v] = k
    return best
