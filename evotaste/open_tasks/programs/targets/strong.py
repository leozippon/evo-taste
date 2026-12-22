# Strong: rounds of restarts and repairs. Restarts are of two kinds, in turn. One runs the standard program's
# elimination with each removal score drawn up to NOISE above its value (the very first without), then prunes the
# starting set: each starting vertex, dearest first, is dropped if the rest still activates every vertex. The other
# starts every vertex and drops them the same way in a noisy order, dearest for its number of neighbours first (reverse
# deletion). The rest of a round repairs the best set by one of two moves at random. Either up to DROP of its starting
# vertices are dropped, the vertices the others still activate leave the graph and count for their neighbours, the
# elimination picks the further vertices to start, and the whole set is pruned; or one vertex not starting is added and
# the starting vertices within two steps of it are pruned. The new set is kept unless it costs more. A vertex can be
# dropped from a set that activates every vertex exactly when the rest activate it: its starting neighbours are counted
# first, and the activation spreads from the rest only if they are too few, stopping once the vertex is active. The
# first round is the whole search at EFFORT 1, and each further one starts from the best set so far. The amount of
# search is counted in edge visits, an elimination weighing ELIMINATION times n + 2m, and OPERATION more for each
# restart or repair.
import heapq
import random

EFFORT = 1.0  # scales the amount of search
WORK = 11000000  # edge visits in a round
SHARE = 0.3  # the share of a round spent on restarts
NOISE = 0.6  # how far above its value a removal score is drawn, or a vertex's place in the order of deletion
DROP = 3  # the most starting vertices dropped in a repair
ELIMINATION = 11  # an elimination's weight in activation checks
OPERATION = 2000  # the edge visits a restart or repair costs besides its own, so that tiny graphs end too


def eliminate(n, nb, thresholds, costs, rng, noise, active):
    """The vertices to start besides the active ones, which leave the graph and count for their neighbours."""
    need = [0 if active[v] else max(0, thresholds[v] - sum(active[u] for u in nb[v])) for v in range(n)]
    nb = [set() if active[v] else {u for u in x if not active[u]} for v, x in enumerate(nb)]
    left = [len(x) for x in nb]
    gone = list(active)
    chosen = []
    ready, short, heap = [], [], []
    version = [0] * n

    def file(v):
        if need[v] == 0:
            ready.append(v)
        elif left[v] < need[v]:
            short.append(v)
        else:
            version[v] += 1
            score = costs[v] * need[v] / (left[v] * (left[v] + 1)) * (1 + noise * rng.random())
            heapq.heappush(heap, (-score, v, version[v]))

    for v in range(n):
        if not gone[v]:
            file(v)
    while True:
        v = None
        while ready and v is None:
            v = ready.pop()
            v = None if gone[v] else v
        helps = v is not None
        while short and v is None:
            v = short.pop()
            v = None if gone[v] or need[v] == 0 or left[v] >= need[v] else v
            if v is not None:
                chosen.append(v)
                helps = True
        while heap and v is None:
            _, v, mark = heapq.heappop(heap)
            v = None if gone[v] or mark != version[v] or need[v] == 0 or left[v] < need[v] else v
        if v is None:
            break
        gone[v] = True
        for u in nb[v]:
            nb[u].discard(v)
            left[u] -= 1
            if helps and need[u] > 0:
                need[u] -= 1
            file(u)
    return chosen


def start(n, edges, thresholds, costs, seed):
    rng = random.Random(seed)
    nb = [[] for _ in range(n)]
    for u, v in edges:
        nb[u].append(v)
        nb[v].append(u)
    check = n + 2 * len(edges)  # the edge visits of a whole activation
    work = 0

    def spread(chosen, target=None):
        """The vertices the chosen ones make active, a mark per vertex; with a target, stopping once it is active."""
        nonlocal work
        active, count, queue = [False] * n, [0] * n, list(chosen)
        for v in chosen:
            active[v] = True
        work += n
        for u in queue:
            work += len(nb[u])
            for v in nb[u]:
                count[v] += 1
                if not active[v] and count[v] >= thresholds[v]:
                    active[v] = True
                    if v == target:
                        return active
                    queue.append(v)
        return active

    def prune(chosen, order):
        """From a set that activates every vertex: the vertices of `order` in it dropped in turn where the rest still
        activate them. One pass leaves none of them that could be dropped, since a smaller rest activates less."""
        nonlocal work
        inside = [False] * n
        for v in chosen:
            inside[v] = True
        for v in order:
            if not inside[v]:
                continue
            inside[v] = False
            work += len(nb[v])
            if sum(inside[u] for u in nb[v]) >= thresholds[v]:
                continue
            if not spread([u for u in range(n) if inside[u]], v)[v]:
                inside[v] = True
        return [v for v in range(n) if inside[v]]

    def dearest(vertices):
        return sorted(vertices, key=lambda v: -costs[v])

    def eliminated(keep, noise):  # the kept vertices, the others found by elimination, all pruned
        nonlocal work
        work += ELIMINATION * check + OPERATION
        chosen = keep + eliminate(n, nb, thresholds, costs, rng, noise, spread(keep))
        return prune(chosen, dearest(chosen))

    def deleted():  # reverse deletion from every vertex
        nonlocal work
        work += OPERATION
        return prune(range(n), sorted(range(n), key=lambda v: -costs[v] * (1 + NOISE * rng.random()) / len(nb[v])))

    def added(chosen):  # a vertex added, the starting vertices within two steps of it pruned
        nonlocal work
        work += OPERATION
        inside = set(chosen)
        u = rng.choice([v for v in range(n) if v not in inside])
        near = set(nb[u]).union(*(nb[x] for x in nb[u]))
        return prune(chosen + [u], dearest(near & inside))

    def price(chosen):
        return sum(costs[v] for v in chosen)

    best, restarts = None, 0
    total = EFFORT * WORK
    while work < total:
        begun = work
        while work - begun < SHARE * WORK and work < total:  # restarts
            chosen = deleted() if restarts % 2 else eliminated([], NOISE if best else 0.0)
            restarts += 1
            if best is None or price(chosen) < price(best):
                best = chosen
        current = best
        while work - begun < WORK and work < total:  # repairs of the current set
            if rng.random() < 0.5:
                drop = set(rng.sample(current, min(len(current), rng.randint(1, DROP))))
                chosen = eliminated([v for v in current if v not in drop], NOISE)
            else:
                chosen = added(current)
            if price(chosen) <= price(current):
                current = chosen
                if price(chosen) < price(best):
                    best = chosen
    return best
