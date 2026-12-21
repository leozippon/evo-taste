# Strong: the standard program's elimination, then simulated annealing over orders of the vertices. In an order, the
# vertices that start are those with fewer neighbours before them than their threshold, and that set works; only the
# order of neighbours matters, so a vertex's place is a real number and a move puts it between two of its neighbours,
# usually just after as many of them as its threshold. A move changes the vertex and the neighbours it passes, which
# are counted at once. Each round anneals from the best order so far, at temperatures from a third of the mean cost
# down to a fiftieth; the first round is the whole search at EFFORT 1. The cheapest set seen is returned. The amount
# of search is counted in moves tried, each weighing 6 + the number of neighbours of the vertex moved.
import heapq
import math
import random

EFFORT = 1.0  # scales the amount of search
WORK = 3000000  # moves tried at EFFORT 1, each weighing 6 + its vertex's number of neighbours; one round
HOT, COLD = 1 / 3, 1 / 50  # the temperatures at the start and end of a round, in mean costs


def eliminate(n, nb, thresholds, costs):
    nb = [set(x) for x in nb]
    need = list(thresholds)
    left = [len(x) for x in nb]
    gone = [False] * n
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
            heapq.heappush(heap, (-costs[v] * need[v] / (left[v] * (left[v] + 1)), v, version[v]))

    for v in range(n):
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
    chosen = eliminate(n, nb, thresholds, costs)
    # the order in which the chosen set makes the vertices active
    order, active, count = list(chosen), [False] * n, [0] * n
    for v in chosen:
        active[v] = True
    for u in order:
        for v in nb[u]:
            count[v] += 1
            if not active[v] and count[v] >= thresholds[v]:
                active[v] = True
                order.append(v)
    place = [0.0] * n
    for i, v in enumerate(order):
        place[v] = float(i)
    before = [sum(place[u] < place[v] for u in nb[v]) for v in range(n)]
    cost = sum(costs[v] for v in range(n) if before[v] < thresholds[v])
    best, best_set = cost, list(chosen)
    best_place = list(place)
    mean = sum(costs) / n
    hot, cold = mean * HOT, mean * COLD
    work, total = 0, EFFORT * WORK
    while work < total:
        place = list(best_place)
        before = [sum(place[u] < place[v] for u in nb[v]) for v in range(n)]
        cost = best
        done, moves = 0, 0  # the work of this round, and its moves
        while done < WORK and work + done < total:
            if moves % n == 0:  # places renumbered in their order, so that they stay apart
                for i, v in enumerate(sorted(range(n), key=place.__getitem__)):
                    place[v] = float(i)
            moves += 1
            temperature = hot * (cold / hot) ** (done / WORK)
            v = rng.randrange(n)
            done += 6 + len(nb[v])
            near = sorted(place[u] for u in nb[v])
            k = thresholds[v] if rng.random() < 0.7 else rng.randint(0, len(near))
            low = near[k - 1] if k > 0 else near[0] - 1.0
            high = near[k] if k < len(near) else near[-1] + 1.0
            new = low + (high - low) * (0.25 + 0.5 * rng.random())
            if not low < new < high:
                continue
            old = place[v]
            change = costs[v] * ((k < thresholds[v]) - (before[v] < thresholds[v]))
            for u in nb[v]:
                if new < place[u] < old:  # v now before u
                    change -= costs[u] * (before[u] + 1 >= thresholds[u] > before[u])
                elif old < place[u] < new:  # v now after u
                    change += costs[u] * (before[u] - 1 < thresholds[u] <= before[u])
            if change > 0 and rng.random() >= math.exp(-change / temperature):
                continue
            for u in nb[v]:
                if new < place[u] < old:
                    before[u] += 1
                elif old < place[u] < new:
                    before[u] -= 1
            before[v] = k
            place[v] = new
            cost += change
            if cost < best:
                best, best_place = cost, list(place)
                best_set = [u for u in range(n) if before[u] < thresholds[u]]
        work += done
    return best_set
