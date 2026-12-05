# Strong: the greedy rule GWMIN, then an iterated local search: improving moves (add a free vertex; put in a vertex
# heavier than its chosen neighbours, which leave; take out a chosen vertex for a heavier set of its neighbours that no
# other chosen vertex touches), kicks that force random vertices in, and the best set kept.
import heapq
import random

EFFORT = 1.0  # scales the number of kicks
KICKS_PER_VERTEX = 2


def _gwmin(n, adj, w):
    alive = [True] * n
    degree = [len(a) for a in adj]
    heap = [(-w[v] / (degree[v] + 1), v) for v in range(n)]
    heapq.heapify(heap)
    chosen = []
    while heap:
        key, v = heapq.heappop(heap)
        if not alive[v] or key != -w[v] / (degree[v] + 1):
            continue
        chosen.append(v)
        gone = [v] + [u for u in adj[v] if alive[u]]
        for u in gone:
            alive[u] = False
        for u in gone:
            for x in adj[u]:
                if alive[x]:
                    degree[x] -= 1
                    heapq.heappush(heap, (-w[x] / (degree[x] + 1), x))
    return chosen


class _State:
    def __init__(self, n, adj, w, chosen):
        self.adj, self.w = adj, w
        self.inside = [False] * n
        self.tight = [0] * n  # chosen neighbours
        self.around = [0] * n  # their weight
        self.total = 0
        self.log = []  # the vertices added (+v + 1) and removed (-v - 1) since the last commit
        for v in chosen:
            self.add(v)
        self.log = []

    def add(self, v):
        self.inside[v] = True
        self.total += self.w[v]
        for u in self.adj[v]:
            self.tight[u] += 1
            self.around[u] += self.w[v]
        self.log.append(v + 1)

    def remove(self, v):
        self.inside[v] = False
        self.total -= self.w[v]
        for u in self.adj[v]:
            self.tight[u] -= 1
            self.around[u] -= self.w[v]
        self.log.append(-v - 1)

    def undo(self):
        """Back to the set of the last commit."""
        for x in reversed(self.log):
            if x > 0:
                self.remove(x - 1)
            else:
                self.add(-x - 1)
        self.log = []

    def put_in(self, v, todo):
        """v in, its chosen neighbours out; the vertices whose moves may have changed go to `todo`."""
        out = [u for u in self.adj[v] if self.inside[u]]
        for u in out:
            self.remove(u)
        self.add(v)
        for x in out + [v]:
            todo.add(x)
            for y in self.adj[x]:
                todo.add(y)
                for z in self.adj[y]:
                    if self.inside[z]:
                        todo.add(z)

    def search(self, todo):
        """Improving moves until none is left among the vertices in `todo` (and those the moves touch)."""
        adj, w, inside = self.adj, self.w, self.inside
        while todo:
            v = todo.pop()
            if not inside[v]:
                if w[v] > self.around[v]:  # a free vertex (around 0), or heavier than its chosen neighbours
                    self.put_in(v, todo)
                continue
            # v out: its neighbours whose only chosen neighbour is v become free; choose among them, heaviest first
            free = sorted((u for u in adj[v] if self.tight[u] == 1), key=lambda u: (-w[u], u))
            picked, blocked = [], set()
            for u in free:
                if u not in blocked:
                    picked.append(u)
                    blocked.update(adj[u])
            if sum(w[u] for u in picked) > w[v]:
                self.remove(v)
                for u in picked:
                    self.put_in(u, todo)


def select(n, edges, weights, seed):
    rng = random.Random(seed)
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    state = _State(n, adj, weights, _gwmin(n, adj, weights))
    state.search(set(range(n)))
    state.log = []
    best, best_total = list(state.inside), state.total
    for _ in range(int(EFFORT * KICKS_PER_VERTEX * n)):
        todo = set()
        for v in rng.sample(range(n), rng.randint(1, 3)):  # kick: force random vertices in
            if not state.inside[v]:
                state.put_in(v, todo)
        state.search(todo)
        if state.total >= best_total:  # accepted: the current set is never worse than the best
            state.log = []
            if state.total > best_total:
                best, best_total = list(state.inside), state.total
        else:
            state.undo()
    return [v for v in range(n) if best[v]]
