# Strong: the plan of the greedy (the route with the lowest cost per unit if it carried as much as it can, then the
# next), completed to a spanning tree of routes (a corner of the transport problem); then pivots: a route outside the
# tree enters it, carrying as much as the cycle it closes in the tree allows, and a route of the cycle that it empties
# leaves. The cost change of every entering route, fixed charges included, is found in one pass over the tree per
# source. The search makes, source by source, the best improving pivot of the source's routes while one is left, then
# kicks the plan by one to three pivots (each among the three least worsening that move units, for the routes of a
# random source) and descends again, keeping the result when it costs no more. The cheapest plan seen is returned.
# The amount of search is counted in passes over all routes, weighted by their number.
import random

EFFORT = 1.0  # scales the amount of search
WORK = 700  # passes over all routes at EFFORT 1, one counting the number of routes / 1000


def _greedy(supplies, demands, costs, fixed):
    m, n = len(supplies), len(demands)
    left, need = list(supplies), list(demands)
    x = [[0] * n for _ in range(m)]
    while sum(left) > 0:
        best, at = None, None
        for i in range(m):
            if left[i]:
                for j in range(n):
                    if need[j]:
                        q = min(left[i], need[j])
                        unit = costs[i][j] + fixed[i][j] / q
                        if best is None or unit < best:
                            best, at = unit, (i, j)
        i, j = at
        q = min(left[i], need[j])
        x[i][j] += q
        left[i] -= q
        need[j] -= q
    return x


class _Plan:
    """A corner: the flows x and the spanning tree of routes (nodes: sources 0..m-1, sinks m..m+n-1)."""

    def __init__(self, x, costs, fixed):
        self.m, self.n = len(x), len(x[0])
        self.x, self.c, self.f = x, costs, fixed
        m, n = self.m, self.n
        self.adj = [set() for _ in range(m + n)]
        root = list(range(m + n))

        def find(a):
            while root[a] != a:
                root[a] = root[root[a]]
                a = root[a]
            return a

        added = 0
        for _, _, i, j in sorted((x[i][j] == 0, costs[i][j], i, j) for i in range(m) for j in range(n)):
            if added == m + n - 1:  # the used routes first (the greedy's form a forest), then the cheapest others
                break
            if find(i) != find(m + j):
                root[find(i)] = find(m + j)
                self.adj[i].add(m + j)
                self.adj[m + j].add(i)
                added += 1

    def cost(self):
        return sum(q * c + (f if q else 0)
                   for row, cr, fr in zip(self.x, self.c, self.f) for q, c, f in zip(row, cr, fr))

    def tree_from(self, i):
        """Per node, its parent on the tree path from source i, and along that path: the cost per unit pushed (the
        routes alternate between losing and gaining units, the first losing), the least flow of the losing routes,
        the fixed charges of the losing routes that carry that least flow, and those of the empty gaining routes."""
        m, x, c, f = self.m, self.x, self.c, self.f
        N = m + self.n
        par, unit, least, freed, opened = [-1] * N, [0] * N, [0] * N, [0] * N, [0] * N
        depth = [0] * N
        par[i] = i
        least[i] = float("inf")
        stack = [i]
        while stack:
            u = stack.pop()
            for v in self.adj[u]:
                if par[v] != -1:
                    continue
                par[v] = u
                depth[v] = depth[u] + 1
                a, b = (u, v - m) if u < m else (v, u - m)
                q = x[a][b]
                if depth[v] % 2:  # losing
                    unit[v] = unit[u] - c[a][b]
                    if q < least[u]:
                        least[v], freed[v] = q, f[a][b]
                    else:
                        least[v], freed[v] = least[u], freed[u] + (f[a][b] if q == least[u] else 0)
                    opened[v] = opened[u]
                else:
                    unit[v] = unit[u] + c[a][b]
                    least[v], freed[v] = least[u], freed[u]
                    opened[v] = opened[u] + (f[a][b] if q == 0 else 0)
                stack.append(v)
        return par, unit, least, freed, opened

    def change(self, i, j, tree):
        """The cost change of the pivot that brings route (i, j) into the tree (0 if it carries nothing)."""
        par, unit, least, freed, opened = tree
        v = self.m + j
        q = least[v]
        return q * (self.c[i][j] + unit[v]) + self.f[i][j] + opened[v] - freed[v] if q else 0

    def pivot(self, i, j, tree):
        par = tree[0]
        m, x = self.m, self.x
        path, v = [], m + j
        while v != i:
            path.append((par[v], v))
            v = par[v]
        losing = [(u, v) for k, (u, v) in enumerate(path) if k % 2 == 0]
        q = min(x[min(u, v)][max(u, v) - m] for u, v in losing)
        leave = None
        for k, (u, v) in enumerate(path):
            a, b = min(u, v), max(u, v) - m
            x[a][b] += -q if k % 2 == 0 else q
            if k % 2 == 0 and x[a][b] == 0 and leave is None:
                leave = (u, v)
        x[i][j] += q
        u, v = leave
        self.adj[u].discard(v)
        self.adj[v].discard(u)
        self.adj[i].add(m + j)
        self.adj[m + j].add(i)


def ship(supplies, demands, costs, fixed, seed):
    rng = random.Random(seed)
    m, n = len(supplies), len(demands)
    plan = _Plan(_greedy(supplies, demands, costs, fixed), costs, fixed)
    work = 0

    def descend():
        """Source by source, the best improving pivot that brings in one of its routes, until none is left."""
        nonlocal work
        quiet = 0  # sources in a row without an improving pivot
        i = rng.randrange(m)
        while quiet < m and work < EFFORT * WORK:
            work += n / 1000
            tree = plan.tree_from(i)
            best, at = -1e-9, None
            for j in range(n):
                if m + j not in plan.adj[i]:
                    d = plan.change(i, j, tree)
                    if d < best:
                        best, at = d, j
            if at is None:
                quiet += 1
            else:
                plan.pivot(i, at, tree)
                quiet = 0
            i = (i + 1) % m

    def kick():
        """A pivot among the three least worsening that move units, for the routes of a random source."""
        nonlocal work
        work += n / 1000
        i = rng.randrange(m)
        tree = plan.tree_from(i)
        moves = sorted((plan.change(i, j, tree), j) for j in range(n) if m + j not in plan.adj[i] and tree[2][m + j])
        if moves:
            plan.pivot(i, rng.choice(moves[:3])[1], tree)

    def snapshot():
        return [list(r) for r in plan.x], [set(a) for a in plan.adj]

    descend()
    current, current_cost = snapshot(), plan.cost()
    best, best_cost = current, current_cost
    while work < EFFORT * WORK:
        for _ in range(rng.randint(1, 3)):
            kick()
        descend()
        cost = plan.cost()
        if cost <= current_cost:
            current, current_cost = snapshot(), cost
            if cost < best_cost:
                best, best_cost = current, cost
        else:
            plan.x, plan.adj = [list(r) for r in current[0]], [set(a) for a in current[1]]
    return best[0]
