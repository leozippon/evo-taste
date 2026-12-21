# Strong: rounds of restarts and repairs. A restart runs the standard program's elimination with each removal score
# drawn up to NOISE above its value (the very first without), then prunes the starting set: each starting vertex,
# dearest first, is dropped if the rest still activates every vertex. The rest of a round repairs the best set: up to
# DROP of its starting vertices are dropped, the vertices the others still activate leave the graph and count for
# their neighbours, the elimination picks the further vertices to start, and the whole set is pruned; the new set is
# kept unless it costs more. The first round is the whole search at EFFORT 1, and each further one starts from the
# best set so far. The amount of search is counted in edge visits: an activation check weighs n + 2m, an
# elimination ELIMINATION checks.
import heapq
import random

EFFORT = 1.0  # scales the amount of search
WORK = 16000000  # edge visits in a round
SHARE = 0.3  # the share of a round spent on restarts
NOISE = 0.6  # how far above its value a removal score is drawn
DROP = 3  # the most starting vertices dropped in a repair
ELIMINATION = 11  # an elimination's weight in activation checks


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
    check = n + 2 * len(edges)  # the weight of an activation check

    def closure(chosen):  # the vertices a set makes active, as a mark per vertex, and how many
        active, count, queue = [False] * n, [0] * n, list(chosen)
        for v in chosen:
            active[v] = True
        for u in queue:
            for v in nb[u]:
                count[v] += 1
                if not active[v] and count[v] >= thresholds[v]:
                    active[v] = True
                    queue.append(v)
        return active, len(queue)

    def prune(chosen):  # each starting vertex, dearest first, dropped if the rest still works; the checks made
        chosen, checks = list(chosen), len(chosen)
        for v in sorted(chosen, key=lambda v: -costs[v]):
            rest = [u for u in chosen if u != v]
            if closure(rest)[1] == n:
                chosen = rest
        return chosen, checks

    def repair(keep):  # the kept vertices, the others found by elimination, all pruned; the work done
        active = closure(keep)[0]
        chosen, checks = prune(keep + eliminate(n, nb, thresholds, costs, rng, NOISE if keep or best else 0.0,
                                                active))
        return chosen, check * (ELIMINATION + 1 + checks)

    def price(chosen):
        return sum(costs[v] for v in chosen)

    best = None
    work, total = 0, EFFORT * WORK
    while work < total:
        done = 0
        while done < SHARE * WORK and work + done < total:  # restarts
            chosen, spent = repair([])
            done += spent
            if best is None or price(chosen) < price(best):
                best = chosen
        current = best
        while done < WORK and work + done < total:  # repairs of the current set
            drop = set(rng.sample(current, min(len(current), rng.randint(1, DROP))))
            chosen, spent = repair([v for v in current if v not in drop])
            done += spent
            if price(chosen) <= price(current):
                current = chosen
                if price(chosen) < price(best):
                    best = chosen
        work += done
    return best
