# Strong: greedy graph growing, then the k-way refinement of Fiduccia and Mattheyses (passes of single-vertex moves to
# other parts with room, best gain first, each vertex moved at most once per pass, including moves that lose, rolled
# back to the best cut of the pass), inside an iterated search: move a small connected group of vertices to a
# neighbouring part, refine, and keep the result when its cut is no larger; keep the best partition seen. The amount of
# search is counted in edge visits and gain evaluations, so that it scales with the graph.
import heapq
import random

EFFORT = 1.0  # scales the amount of search
WORK = 8_000_000  # edge visits and gain evaluations at EFFORT 1
STALL = 40  # a pass stops after this many moves without a smaller cut


def _grow(n, adj, k):
    free = [sum(w for _, w in adj[v]) for v in range(n)]
    part = [-1] * n
    for q in range(k - 1):
        share = n // k + (q < n % k)
        inside = [0] * n
        heap = [(free[v], v) for v in range(n) if part[v] < 0]
        heapq.heapify(heap)
        taken = 0
        while taken < share:
            key, v = heapq.heappop(heap)
            if part[v] >= 0 or key != free[v] - inside[v]:
                continue
            part[v] = q
            taken += 1
            for u, w in adj[v]:
                if part[u] < 0:
                    free[u] -= w
                    inside[u] += w
                    heapq.heappush(heap, (free[u] - inside[u], u))
    return [k - 1 if q < 0 else q for q in part]


class _Partition:
    def __init__(self, n, adj, k, capacity):
        self.n, self.adj, self.k, self.capacity = n, adj, k, capacity
        self.work = 0

    def load(self, part):
        n, k, adj = self.n, self.k, self.adj
        self.part = list(part)
        self.size = [0] * k
        self.conn = [[0] * k for _ in range(n)]  # conn[v][q]: weight of v's edges into part q
        for v in range(n):
            self.size[part[v]] += 1
            row = self.conn[v]
            for u, w in adj[v]:
                row[part[u]] += w
        self.cut = sum(sum(row) - row[part[v]] for v, row in enumerate(self.conn)) // 2
        self.work += sum(len(a) for a in adj)

    def move(self, v, q):
        p = self.part[v]
        self.cut -= self.conn[v][q] - self.conn[v][p]
        self.part[v] = q
        self.size[p] -= 1
        self.size[q] += 1
        for u, w in self.adj[v]:
            row = self.conn[u]
            row[p] -= w
            row[q] += w
        self.work += len(self.adj[v])

    def target(self, v):
        """The best part with room for v and the gain of moving v there, if v is on the boundary."""
        p, row, size, cap = self.part[v], self.conn[v], self.size, self.capacity
        best, gain = -1, None
        for q in range(self.k):
            if q != p and row[q] > 0 and size[q] < cap and (gain is None or row[q] > gain):
                best, gain = q, row[q]
        return best, (None if best < 0 else gain - row[p])

    def fm_pass(self):
        stamp = [0] * self.n
        heap = []

        def push(v):
            q, gain = self.target(v)
            stamp[v] += 1
            if q >= 0:
                heapq.heappush(heap, (-gain, v, q, stamp[v]))

        for v in range(self.n):
            push(v)
        self.work += self.n * (4 + self.k)
        locked = [False] * self.n
        moves, start, best_cut, best_len, since = [], self.cut, self.cut, 0, 0
        while heap and since < STALL:
            _, v, q, s = heapq.heappop(heap)
            if locked[v] or s != stamp[v]:
                continue
            if self.size[q] >= self.capacity:
                push(v)
                continue
            moves.append((v, self.part[v]))
            self.move(v, q)
            locked[v] = True
            if self.cut < best_cut:
                best_cut, best_len, since = self.cut, len(moves), 0
            else:
                since += 1
            for u, _ in self.adj[v]:
                if not locked[u]:
                    push(u)
            self.work += len(self.adj[v]) * (4 + self.k)
        for v, p in reversed(moves[best_len:]):
            self.move(v, p)
        return self.cut < start

    def refine(self):
        while self.fm_pass():
            pass

    def perturb(self, rng):
        """Move a small connected group of vertices of one part, around a random boundary vertex, to a neighbouring
        part, as far as that part has room."""
        boundary = [v for v in range(self.n) if self.target(v)[0] >= 0]
        self.work += self.n * (4 + self.k)
        if not boundary:
            return
        v = rng.choice(boundary)
        p, q = self.part[v], self.target(v)[0]
        group, seen, queue = rng.randint(2, max(3, self.n // (6 * self.k))), {v}, [v]
        while queue and group > 0 and self.size[q] < self.capacity:
            x = queue.pop(0)
            self.move(x, q)
            group -= 1
            for u, _ in self.adj[x]:
                if u not in seen and self.part[u] == p:
                    seen.add(u)
                    queue.append(u)


def partition(n, edges, k, capacity, seed):
    rng = random.Random(seed)
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    state = _Partition(n, adj, k, capacity)
    state.load(_grow(n, adj, k))
    state.refine()
    current, current_cut = list(state.part), state.cut
    best, best_cut = list(current), current_cut
    while state.work < EFFORT * WORK:
        state.perturb(rng)
        state.refine()
        if state.cut <= current_cut:
            current, current_cut = list(state.part), state.cut
            if current_cut < best_cut:
                best, best_cut = list(current), current_cut
        else:
            state.load(current)
    return best
