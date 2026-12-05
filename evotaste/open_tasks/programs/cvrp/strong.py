# Strong: the savings algorithm of Clarke and Wright, then ruin and recreate: each round removes a random customer and
# the customers nearest to it, puts them back one by one where they add the least length (in a random, a far-first or
# a large-demand-first order), and keeps the result if it is no longer than the current solution or than the solution
# of HISTORY rounds before (late acceptance); the best solution found kept.
import math
import random

EFFORT = 1.0  # scales the number of rounds
ROUNDS = 4000
HISTORY = 50


def _savings(n, d, demands, capacity):
    savings = sorted(((d[0][i] + d[0][j] - d[i][j], i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1)),
                     reverse=True)
    rid = {c: c for c in range(1, n + 1)}
    members = {c: [c] for c in range(1, n + 1)}
    load = {c: demands[c] for c in range(1, n + 1)}
    for s, i, j in savings:
        if s <= 0:
            break
        ra, rb = rid[i], rid[j]
        if ra == rb or load[ra] + load[rb] > capacity:
            continue
        a, b = members[ra], members[rb]
        if a[-1] != i:
            if a[0] != i:
                continue
            a.reverse()
        if b[0] != j:
            if b[-1] != j:
                continue
            b.reverse()
        a.extend(b)
        load[ra] += load.pop(rb)
        for c in members.pop(rb):
            rid[c] = ra
    return list(members.values())


def _length(routes, d):
    total = 0
    for r in routes:
        prev = 0
        for c in r:
            total += d[prev][c]
            prev = c
        total += d[prev][0]
    return total


def _insert(routes, loads, c, d, demands, capacity):
    """Put customer c where it adds the least length (a new route if nowhere fits)."""
    best = (d[0][c] + d[c][0], None, 0)
    q = demands[c]
    for k, r in enumerate(routes):
        if loads[k] + q > capacity:
            continue
        prev = 0
        for pos, x in enumerate(r):
            extra = d[prev][c] + d[c][x] - d[prev][x]
            if extra < best[0]:
                best = (extra, k, pos)
            prev = x
        extra = d[prev][c] + d[c][0] - d[prev][0]
        if extra < best[0]:
            best = (extra, k, len(r))
    _, k, pos = best
    if k is None:
        routes.append([c])
        loads.append(q)
    else:
        routes[k].insert(pos, c)
        loads[k] += q


def routes(points, demands, capacity, seed):
    rng = random.Random(seed)
    n = len(points) - 1
    d = [[int(math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) + 0.5) for q in points] for p in points]
    near = [sorted(range(1, n + 1), key=lambda x: (d[c][x], x)) for c in range(n + 1)]  # customers by distance from c
    current = _savings(n, d, demands, capacity)
    current_length = _length(current, d)
    best, best_length = [list(r) for r in current], current_length
    late = [current_length] * HISTORY
    for t in range(int(EFFORT * ROUNDS)):
        seed_customer = rng.randint(1, n)
        removed = near[seed_customer][:rng.randint(5, max(5, min(20, n // 5)))]
        gone = set(removed)
        routes_ = [[c for c in r if c not in gone] for r in current]
        routes_ = [r for r in routes_ if r]
        loads = [sum(demands[c] for c in r) for r in routes_]
        order = rng.randrange(3)
        if order == 0:
            rng.shuffle(removed)
        elif order == 1:
            removed.sort(key=lambda c: -d[0][c])
        else:
            removed.sort(key=lambda c: -demands[c])
        for c in removed:
            _insert(routes_, loads, c, d, demands, capacity)
        length = _length(routes_, d)
        if length <= current_length or length <= late[t % HISTORY]:
            current, current_length = routes_, length
            if length < best_length:
                best, best_length = [list(r) for r in routes_], length
        late[t % HISTORY] = current_length
    return best
