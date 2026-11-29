# Strong: longest processing time first, then an iterated local search on the sum of squared loads: moves of a job and
# swaps of two jobs between a heavier and a lighter machine whenever they even the two out, random swaps as kicks, and
# the schedule of the least makespan kept.
import random

EFFORT = 1.0  # scales the number of kicks
ROUNDS = 400


def _lpt(durations, machines):
    loads = [0] * machines
    jobs = [[] for _ in range(machines)]
    for i in sorted(range(len(durations)), key=lambda i: -durations[i]):
        k = min(range(machines), key=loads.__getitem__)
        jobs[k].append(i)
        loads[k] += durations[i]
    return jobs, loads


def _even_out(jobs, loads, d):
    """While one exists, apply the best move or swap between the busiest machine a and another machine b that evens
    the two out (moving t units from a to b, 0 < t < load[a] - load[b], lowers the sum of squared loads by
    2t(diff - t))."""
    m = len(loads)
    while True:
        a = max(range(m), key=loads.__getitem__)
        best = None
        for b in range(m):
            diff = loads[a] - loads[b]
            if diff < 2:
                continue
            for x, j in enumerate(jobs[a]):
                t = d[j]
                if t < diff and (best is None or t * (diff - t) > best[0]):
                    best = (t * (diff - t), a, b, x, None)
                for y, i in enumerate(jobs[b]):
                    t = d[j] - d[i]
                    if 0 < t < diff and (best is None or t * (diff - t) > best[0]):
                        best = (t * (diff - t), a, b, x, y)
        if best is None:
            return
        _, a, b, x, y = best
        j = jobs[a].pop(x)
        jobs[b].append(j)
        loads[a] -= d[j]
        loads[b] += d[j]
        if y is not None:
            i = jobs[b].pop(y)
            jobs[a].append(i)
            loads[b] -= d[i]
            loads[a] += d[i]


def schedule(durations, machines, seed):
    rng = random.Random(seed)
    d = durations
    jobs, loads = _lpt(d, machines)
    _even_out(jobs, loads, d)
    best = (max(loads), [list(js) for js in jobs])
    lower = -(-sum(d) // machines)
    for _ in range(int(EFFORT * ROUNDS)):
        if best[0] == lower:
            break
        jobs = [list(js) for js in best[1]]
        loads = [sum(d[i] for i in js) for js in jobs]
        for _ in range(2):  # kick: swap random jobs of two random machines
            a, b = rng.sample(range(machines), 2)
            if jobs[a] and jobs[b]:
                x, y = rng.randrange(len(jobs[a])), rng.randrange(len(jobs[b]))
                jobs[a][x], jobs[b][y] = jobs[b][y], jobs[a][x]
                loads[a] += d[jobs[a][x]] - d[jobs[b][y]]
                loads[b] += d[jobs[b][y]] - d[jobs[a][x]]
        _even_out(jobs, loads, d)
        if max(loads) <= best[0]:
            best = (max(loads), jobs)
    machine = [0] * len(d)
    for k, js in enumerate(best[1]):
        for i in js:
            machine[i] = k
    return machine
