# Strong: orderings of Cuthill and McKee from several roots, the narrowest kept; then a descent that takes an end of a
# longest edge and exchanges it with the vertex at a number within its neighbours' reach (nearest the middle of that
# range first) whenever that lowers, lexicographically, the counts of edges of the largest and second-largest lengths
# without lengthening any edge beyond the width; inside an iterated search that exchanges a random end of a longest
# edge with a random vertex within reach, descends, and keeps the result when it is no worse; the best numbering seen
# is returned. The amount of search is counted in edge visits, so that it scales with the graph.
import random
from collections import deque

EFFORT = 1.0  # scales the amount of search
WORK = 7_500_000  # edge visits at EFFORT 1
ROOTS = 8
CANDIDATES = 10


def _levels(adj, root):
    depth, queue, order = {root: 0}, deque([root]), []
    while queue:
        v = queue.popleft()
        order.append(v)
        for u in adj[v]:
            if u not in depth:
                depth[u] = depth[v] + 1
                queue.append(u)
    return depth, order


def _peripheral(adj, start):
    v, ecc = start, -1
    while True:
        depth, order = _levels(adj, v)
        far = depth[order[-1]]
        if far <= ecc:
            return v
        ecc = far
        v = min((u for u in order if depth[u] == far), key=lambda u: (len(adj[u]), u))


def _cuthill_mckee(n, adj, root=None):
    """The ordering of Cuthill and McKee, from `root` in its component and from a pseudo-peripheral vertex in the
    others (in all of them when `root` is None)."""
    seen, order = [False] * n, []
    for start in ([] if root is None else [root]) + sorted(range(n), key=lambda v: (len(adj[v]), v)):
        if seen[start]:
            continue
        first = start if start == root else _peripheral(adj, start)
        seen[first] = True
        queue = deque([first])
        while queue:
            v = queue.popleft()
            order.append(v)
            for u in sorted((u for u in adj[v] if not seen[u]), key=lambda u: (len(adj[u]), u)):
                seen[u] = True
                queue.append(u)
    out = [0] * n
    for i, v in enumerate(order):
        out[v] = i
    return out


class _Numbering:
    def __init__(self, n, adj, edges, work):
        self.n, self.adj, self.edges, self.work = n, adj, edges, work

    def load(self, number):
        self.work[0] += self.n
        self.number = list(number)
        self.at = [0] * self.n
        for v, i in enumerate(number):
            self.at[i] = v
        self.count = [0] * (self.n + 1)
        for u, v in self.edges:
            self.count[abs(number[u] - number[v])] += 1
        self.width = max((L for L, c in enumerate(self.count) if c), default=0)
        self.work[0] += len(self.edges)

    def key(self):
        b = self.width
        return (b, self.count[b], self.count[b - 1] if b > 0 else 0)

    def delta(self, u, v):
        """The changes in the counts of edge lengths if u and v exchange numbers."""
        number, d = self.number, {}
        nu, nv = number[u], number[v]
        for a, na, nb, other in ((u, nu, nv, v), (v, nv, nu, u)):
            for x in self.adj[a]:
                if x == other:
                    continue
                old, new = abs(na - number[x]), abs(nb - number[x])
                if old != new:
                    d[old] = d.get(old, 0) - 1
                    d[new] = d.get(new, 0) + 1
        self.work[0] += len(self.adj[u]) + len(self.adj[v])
        return d

    def better(self, d):
        b, count = self.width, self.count
        if any(L > b and c > 0 for L, c in d.items()):
            return False
        return (count[b] + d.get(b, 0), count[b - 1] + d.get(b - 1, 0)) < (count[b], count[b - 1])

    def exchange(self, u, v, d):
        nu, nv = self.number[u], self.number[v]
        self.number[u], self.number[v] = nv, nu
        self.at[nu], self.at[nv] = v, u
        for L, c in d.items():
            self.count[L] += c
        while self.width > 0 and self.count[self.width] == 0:
            self.width -= 1

    def reach(self, u):
        """The numbers u may take without any of its edges reaching the width (an empty range if none)."""
        ns = [self.number[x] for x in self.adj[u]]
        self.work[0] += len(ns)
        return max(0, max(ns) - self.width + 1), min(self.n - 1, min(ns) + self.width - 1)

    def critical(self):
        b, number = self.width, self.number
        self.work[0] += len(self.edges)
        return sorted({x for u, v in self.edges if abs(number[u] - number[v]) == b for x in (u, v)})

    def descend(self, rng):
        while self.width > 1:
            improved = False
            critical = self.critical()
            for u in rng.sample(critical, len(critical)):
                lo, hi = self.reach(u)
                if lo > hi:
                    continue
                mid = (lo + hi) // 2
                tried = 0
                for step in range(hi - lo + 1):
                    p = mid + (step + 1) // 2 * (1 if step % 2 else -1)
                    if not lo <= p <= hi or p == self.number[u]:
                        continue
                    v = self.at[p]
                    d = self.delta(u, v)
                    if self.better(d):
                        self.exchange(u, v, d)
                        improved = True
                        break
                    tried += 1
                    if tried == CANDIDATES:
                        break
                if improved:
                    break
            if not improved or self.work[0] >= self.limit:
                return

    def kick(self, rng):
        u = rng.choice(self.critical())
        lo, hi = self.reach(u)
        lo, hi = (lo, hi) if lo <= hi else (max(0, self.number[u] - self.width), min(self.n - 1, self.number[u] +
                                                                                       self.width))
        v = self.at[rng.randint(lo, hi)]
        if v != u:
            self.exchange(u, v, self.delta(u, v))
            self.width = max(L for L, c in enumerate(self.count) if c)
        self.work[0] += self.n


def number(n, edges, seed):
    rng = random.Random(seed)
    if not edges:
        return list(range(n))
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    work = [0]
    state = _Numbering(n, adj, edges, work)
    state.limit = EFFORT * WORK
    best = None
    for root in [None] + rng.sample(range(n), min(n, ROOTS - 1)):
        state.load(_cuthill_mckee(n, adj, root))
        if best is None or state.key() < best[0]:
            best = (state.key(), list(state.number))
    state.load(best[1])
    state.descend(rng)
    current = (state.key(), list(state.number))
    best = current
    while work[0] < state.limit:
        state.kick(rng)
        state.descend(rng)
        work[0] += n
        if state.key() <= current[0]:
            current = (state.key(), list(state.number))
            if current[0] < best[0]:
                best = current
        else:
            state.load(current[1])
    return best[1]
