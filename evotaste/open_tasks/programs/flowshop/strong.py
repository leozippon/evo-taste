# Strong: the insertion heuristic of Nawaz, Enscore and Ham, then the iterated greedy search of Ruiz and Stuetzle:
# remove a few random jobs (three to ten) and insert them again one by one where each fits best, improve by moving
# single jobs to their best positions until none improves, and accept the new order when it is better or, at random,
# when it is a little worse (with a constant temperature); keep the best order seen. The amount of search is counted
# in evaluated schedule cells, so that it scales with the instance's size.
import math
import random

EFFORT = 1.0  # scales the amount of search
WORK = 8_500_000  # schedule cells evaluated, at EFFORT 1
DESTROY = (3, 10)  # the number of jobs removed, drawn in this range
TEMPERATURE = 0.4


class _Budget:
    def __init__(self, cells):
        self.left = cells

    def spend(self, cells):
        self.left -= cells


def _best_position(times, seq, x, budget):
    m, n = len(times[0]), len(seq)
    budget.spend(3 * (n + 1) * m)
    head = [[0] * m for _ in range(n + 1)]
    for i, j in enumerate(seq):
        prev, row, p, t = head[i], head[i + 1], times[j], 0
        for k in range(m):
            a = prev[k]
            t = (a if a > t else t) + p[k]
            row[k] = t
    tail = [[0] * m for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        nxt, row, p, t = tail[i + 1], tail[i], times[seq[i]], 0
        for k in range(m - 1, -1, -1):
            a = nxt[k]
            t = (a if a > t else t) + p[k]
            row[k] = t
    px, best_i, best = times[x], 0, None
    for i in range(n + 1):
        h, q, t, span = head[i], tail[i], 0, 0
        for k in range(m):
            a = h[k]
            t = (a if a > t else t) + px[k]
            v = t + q[k]
            if v > span:
                span = v
        if best is None or span < best:
            best_i, best = i, span
    return best_i, best


def _improve(times, seq, span, rng, budget):
    """Move single jobs, in random order, to their best positions while that shortens the makespan."""
    improved = True
    while improved and budget.left > 0:
        improved = False
        for x in rng.sample(seq, len(seq)):
            i = seq.index(x)
            rest = seq[:i] + seq[i + 1:]
            k, new = _best_position(times, rest, x, budget)
            if new < span:
                rest.insert(k, x)
                seq, span, improved = rest, new, True
    return seq, span


def order(times, seed):
    rng = random.Random(seed)
    n, m = len(times), len(times[0])
    budget = _Budget(EFFORT * WORK)
    seq, span = [], 0
    for j in sorted(range(n), key=lambda j: -sum(times[j])):
        i, span = _best_position(times, seq, j, budget)
        seq.insert(i, j)
    seq, span = _improve(times, seq, span, rng, budget)
    best, best_span = list(seq), span
    temperature = TEMPERATURE * sum(map(sum, times)) / (n * m * 10)
    while budget.left > 0 and n > 1:
        removed = rng.sample(seq, min(n - 1, rng.randint(*DESTROY)))
        trial = [j for j in seq if j not in removed]
        for x in removed:
            i, trial_span = _best_position(times, trial, x, budget)
            trial.insert(i, x)
        trial, trial_span = _improve(times, trial, trial_span, rng, budget)
        if trial_span < span or rng.random() < math.exp(-(trial_span - span) / temperature):
            seq, span = trial, trial_span
            if span < best_span:
                best, best_span = list(seq), span
    return best
