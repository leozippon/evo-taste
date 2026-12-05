# Strong: the active schedule of Giffler and Thompson (most work remaining), then the tabu search of Nowicki and
# Smutnicki's neighbourhood: on a critical path of the disjunctive graph, exchange the first two or the last two
# operations of each block of operations on one machine; choose the best exchange by Taillard's estimate of the new
# makespan among those not tabu (an exchange that would restore a recently reversed order is tabu for a random tenure,
# unless it beats the best schedule), and restart from the best schedule after a long run without improvement. The
# amount of search is counted in visited operations, so that it scales with the instance.
import random
from collections import deque

EFFORT = 1.0  # scales the amount of search
WORK = 2_400_000  # operations visited, at EFFORT 1
STALL = 400  # iterations without a better schedule before going back to the best one


def _giffler_thompson(jobs):
    n = len(jobs)
    nxt, ready, free = [0] * n, [0] * n, {}
    left = [sum(d for _, d in job) for job in jobs]
    seqs = {}
    for _ in range(sum(len(job) for job in jobs)):
        cand = [j for j in range(n) if nxt[j] < len(jobs[j])]
        est = {j: max(ready[j], free.get(jobs[j][nxt[j]][0], 0)) for j in cand}
        first = min(cand, key=lambda j: (est[j] + jobs[j][nxt[j]][1], j))
        machine = jobs[first][nxt[first]][0]
        end = est[first] + jobs[first][nxt[first]][1]
        conflict = [j for j in cand if jobs[j][nxt[j]][0] == machine and est[j] < end]
        j = min(conflict, key=lambda j: (-left[j], j))
        machine, d = jobs[j][nxt[j]]
        seqs.setdefault(machine, []).append((j, nxt[j]))
        ready[j] = free[machine] = est[j] + d
        left[j] -= d
        nxt[j] += 1
    return seqs


class _Shop:
    def __init__(self, jobs, work):
        self.work = work
        self.op = {}  # (job, index) -> operation id
        self.p, self.pj, self.sj = [], [], []
        for j, job in enumerate(jobs):
            for o, (_, d) in enumerate(job):
                v = len(self.p)
                self.op[(j, o)] = v
                self.p.append(d)
                self.pj.append(v - 1 if o > 0 else -1)
                self.sj.append(v + 1 if o + 1 < len(job) else -1)
        self.N = len(self.p)

    def set_sequences(self, seqs):
        self.seqs = [list(s) for s in seqs]
        self.pm, self.sm = [-1] * self.N, [-1] * self.N
        for s in self.seqs:
            for a, b in zip(s, s[1:]):
                self.sm[a], self.pm[b] = b, a

    def evaluate(self):
        """Heads, tails and makespan of the current sequences (None if they contain a cycle)."""
        N, p, pj, pm, sj, sm = self.N, self.p, self.pj, self.pm, self.sj, self.sm
        indeg = [(pj[v] >= 0) + (pm[v] >= 0) for v in range(N)]
        queue = deque(v for v in range(N) if indeg[v] == 0)
        order, head = [], [0] * N
        while queue:
            v = queue.popleft()
            order.append(v)
            end = head[v] + p[v]
            for w in (sj[v], sm[v]):
                if w >= 0:
                    if end > head[w]:
                        head[w] = end
                    indeg[w] -= 1
                    if indeg[w] == 0:
                        queue.append(w)
        self.work[0] += 3 * N
        if len(order) < N:
            return False
        tail = [0] * N
        for v in reversed(order):
            t = 0
            for w in (sj[v], sm[v]):
                if w >= 0 and tail[w] + p[w] > t:
                    t = tail[w] + p[w]
            tail[v] = t
        self.head, self.tail = head, tail
        self.span = max(head[v] + p[v] for v in range(N))
        return True

    def blocks(self):
        """The blocks of a critical path, each a list of operations on one machine."""
        head, tail, p, pj, pm = self.head, self.tail, self.p, self.pj, self.pm
        v = max(range(self.N), key=lambda v: (head[v] + p[v], -v))
        path = [v]
        while head[v] > 0:
            u = pm[v] if pm[v] >= 0 and head[pm[v]] + p[pm[v]] == head[v] else pj[v]
            path.append(u)
            v = u
        path.reverse()
        out = [[path[0]]]
        for a, b in zip(path, path[1:]):
            if self.pm[b] == a:
                out[-1].append(b)
            else:
                out.append([b])
        return out

    def moves(self):
        bl = self.blocks()
        out = set()
        for i, b in enumerate(bl):
            if len(b) < 2:
                continue
            if i > 0:
                out.add((b[0], b[1]))
            if i < len(bl) - 1:
                out.add((b[-2], b[-1]))
        return sorted(out)

    def estimate(self, u, v):
        """Taillard's estimate of the makespan after exchanging u and v (u directly before v on a machine)."""
        head, tail, p, pj, sj, pm, sm = self.head, self.tail, self.p, self.pj, self.sj, self.pm, self.sm
        a, b = pm[u], sm[v]
        hv = max(head[pj[v]] + p[pj[v]] if pj[v] >= 0 else 0, head[a] + p[a] if a >= 0 else 0)
        hu = max(head[pj[u]] + p[pj[u]] if pj[u] >= 0 else 0, hv + p[v])
        tu = max(tail[sj[u]] + p[sj[u]] if sj[u] >= 0 else 0, tail[b] + p[b] if b >= 0 else 0)
        tv = max(tail[sj[v]] + p[sj[v]] if sj[v] >= 0 else 0, tu + p[u])
        return max(hv + p[v] + tv, hu + p[u] + tu)

    def exchange(self, u, v):
        for s in self.seqs:
            if self.pm[v] == u and u in s:
                i = s.index(u)
                s[i], s[i + 1] = v, u
                break
        self.set_sequences(self.seqs)


def schedule(jobs, seed):
    rng = random.Random(seed)
    work = [0]
    shop = _Shop(jobs, work)
    seqs = _giffler_thompson(jobs)
    shop.set_sequences([[shop.op[x] for x in seqs[k]] for k in sorted(seqs)])
    shop.evaluate()
    best, best_span = [list(s) for s in shop.seqs], shop.span
    tabu, it, since = {}, 0, 0
    limit = EFFORT * WORK
    while work[0] < limit:
        it += 1
        moves = shop.moves()
        if not moves:
            break
        options = []
        for u, v in moves:
            est = shop.estimate(u, v)
            if tabu.get((v, u), 0) <= it or est < best_span:
                options.append((est, u, v))
        u, v = (min(options)[1:] if options else rng.choice(moves))
        shop.exchange(u, v)
        tabu[(u, v)] = it + rng.randint(8, 14)
        shop.evaluate()
        if shop.span < best_span:
            best, best_span, since = [list(s) for s in shop.seqs], shop.span, 0
        else:
            since += 1
            if since >= STALL:
                shop.set_sequences(best)
                shop.evaluate()
                tabu, since = {}, 0
    shop.set_sequences(best)
    shop.evaluate()
    return [[shop.head[shop.op[(j, o)]] for o in range(len(job))] for j, job in enumerate(jobs)]
