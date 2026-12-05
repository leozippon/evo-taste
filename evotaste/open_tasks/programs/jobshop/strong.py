# Strong: the standard program's schedule (the shortest of the cheap schedules: the operations in index order, each as
# early as possible, and the active and non-delay schedules of Giffler and Thompson under six priority rules, improved
# by exchanges of Nowicki and Smutnicki's neighbourhood while one shortens the makespan), then the tabu search of that
# neighbourhood: on a critical path of the disjunctive graph, exchange the first two or the last two operations of
# each block of operations on one machine; choose the best exchange by Taillard's estimate of the new makespan among
# those not tabu (an exchange that would restore a recently reversed order is tabu for a random tenure, unless it beats
# the best schedule); after a long run without improvement, go back to the best schedule and exchange a few random
# adjacent operations of a critical path before searching on. The amount of search is counted in visited operations,
# so that it scales with the instance.
import random
from collections import deque

EFFORT = 1.0  # scales the amount of search
WORK = 3_400_000  # operations visited, at EFFORT 1
STALL = 400  # iterations without a better schedule before going back to the best one
KICKS = (2, 4)  # random exchanges made then, drawn in this range

# priority rules: smaller first; arguments: job, its operation's duration, the job's work and operations left, the
# operation's earliest start
RULES = (lambda j, d, work, ops, est: (d, j),  # shortest processing time
         lambda j, d, work, ops, est: (-d, j),  # longest processing time
         lambda j, d, work, ops, est: (-work, j),  # most work remaining
         lambda j, d, work, ops, est: (work, j),  # least work remaining
         lambda j, d, work, ops, est: (-ops, -work, j),  # most operations remaining
         lambda j, d, work, ops, est: (est, j))  # first come, first served


def _index_order(jobs):
    """The operations in index order (every job's first, then every job's second, ...), each as early as possible."""
    ready, free, seqs, span = [0] * len(jobs), {}, {}, 0
    for o in range(max(map(len, jobs))):
        for j, job in enumerate(jobs):
            if o < len(job):
                m, d = job[o]
                s = max(ready[j], free.get(m, 0))
                ready[j] = free[m] = s + d
                span = max(span, s + d)
                seqs.setdefault(m, []).append((j, o))
    return span, seqs


def _dispatch(jobs, rule, nondelay):
    """Giffler and Thompson's active schedule (or the non-delay schedule) choosing among conflicting operations by
    `rule`."""
    n = len(jobs)
    nxt, ready, free = [0] * n, [0] * n, {}
    work = [sum(d for _, d in job) for job in jobs]
    seqs, span = {}, 0
    for _ in range(sum(len(job) for job in jobs)):
        cand = [j for j in range(n) if nxt[j] < len(jobs[j])]
        est = {j: max(ready[j], free.get(jobs[j][nxt[j]][0], 0)) for j in cand}
        if nondelay:
            t = min(est.values())
            machine = min(jobs[j][nxt[j]][0] for j in cand if est[j] == t)
            conflict = [j for j in cand if est[j] == t and jobs[j][nxt[j]][0] == machine]
        else:
            first = min(cand, key=lambda j: (est[j] + jobs[j][nxt[j]][1], j))
            machine = jobs[first][nxt[first]][0]
            end = est[first] + jobs[first][nxt[first]][1]
            conflict = [j for j in cand if jobs[j][nxt[j]][0] == machine and est[j] < end]
        j = min(conflict, key=lambda j: rule(j, jobs[j][nxt[j]][1], work[j], len(jobs[j]) - nxt[j], est[j]))
        m, d = jobs[j][nxt[j]]
        seqs.setdefault(m, []).append((j, nxt[j]))
        ready[j] = free[m] = est[j] + d
        span = max(span, est[j] + d)
        work[j] -= d
        nxt[j] += 1
    return span, seqs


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
        self.where = [None] * self.N  # operation -> (its machine's sequence, its place there)
        for k, s in enumerate(self.seqs):
            for i, v in enumerate(s):
                self.where[v] = (k, i)
            for a, b in zip(s, s[1:]):
                self.sm[a], self.pm[b] = b, a

    def evaluate(self):
        """Heads, tails and makespan of the current sequences (None if they contain a cycle)."""
        N, p, pj, pm, sj, sm = self.N, self.p, self.pj, self.pm, self.sj, self.sm
        indeg = [(pj[v] >= 0) + (pm[v] >= 0) for v in range(N)]
        queue = deque(v for v in range(N) if indeg[v] == 0)
        order, head, span, last = [], [0] * N, -1, -1
        while queue:
            v = queue.popleft()
            order.append(v)
            end = head[v] + p[v]
            if end > span or (end == span and v < last):
                span, last = end, v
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
        self.head, self.tail, self.span, self.last = head, tail, span, last  # last: the first operation ending last
        return True

    def blocks(self):
        """The blocks of a critical path, each a list of operations on one machine."""
        head, p, pj, pm = self.head, self.p, self.pj, self.pm
        v = self.last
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
        """Exchange u and v, u directly before v on their machine."""
        pm, sm = self.pm, self.sm
        k, i = self.where[u]
        self.seqs[k][i], self.seqs[k][i + 1] = v, u
        self.where[v], self.where[u] = (k, i), (k, i + 1)
        a, b = pm[u], sm[v]
        pm[v], sm[v], pm[u], sm[u] = a, u, v, b
        if a >= 0:
            sm[a] = v
        if b >= 0:
            pm[b] = u


def _descend(shop):
    """Make the exchange of the neighbourhood with the best estimate that shortens the makespan (trying them in the
    order of their estimates) while there is one."""
    while True:
        span = shop.span
        for _, u, v in sorted((shop.estimate(u, v), u, v) for u, v in shop.moves()):
            kept = shop.head, shop.tail, shop.span, shop.last
            shop.exchange(u, v)
            shop.evaluate()
            if shop.span < span:
                break
            shop.exchange(v, u)
            shop.head, shop.tail, shop.span, shop.last = kept
        else:
            return


def _local_optimum(shop, jobs):
    """Leave the shop at the shortest of the cheap schedules (the operations in index order, and Giffler and
    Thompson's active and non-delay schedules under each rule; the first of equals), improved by `_descend`."""
    cheap = [_index_order(jobs)] + [_dispatch(jobs, rule, nd) for rule in RULES for nd in (False, True)]
    seqs = min(cheap, key=lambda c: c[0])[1]
    shop.set_sequences([[shop.op[x] for x in seqs[k]] for k in sorted(seqs)])
    shop.evaluate()
    _descend(shop)


def schedule(jobs, seed):
    rng = random.Random(seed)
    work = [0]
    shop = _Shop(jobs, work)
    _local_optimum(shop, jobs)  # the standard program's schedule
    work[0] += 13 * shop.N * len(jobs)  # the cheap schedules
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
                for _ in range(rng.randint(*KICKS)):
                    pairs = [(b[i], b[i + 1]) for b in shop.blocks() for i in range(len(b) - 1)]
                    if not pairs:
                        break
                    shop.exchange(*rng.choice(pairs))
                    shop.evaluate()
                tabu, since = {}, 0
    shop.set_sequences(best)
    shop.evaluate()
    return [[shop.head[shop.op[(j, o)]] for o in range(len(job))] for j, job in enumerate(jobs)]
