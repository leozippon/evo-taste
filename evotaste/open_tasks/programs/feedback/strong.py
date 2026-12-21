# Strong: the greedy's removed vertices (after setting aside every vertex no remaining arc enters or none leaves, the
# one with the most arcs in times arcs out, again and again), then simulated annealing in the manner of Galinier,
# Lemamou and Bouzidi: the kept vertices are held in an order where every kept arc goes forward; a move puts a removed
# vertex back, either just after its last kept predecessor or just before its first kept successor (whichever removes
# fewer), and removes the kept vertices that the arcs from or to it would now point backward. A move is made if it
# removes no more vertices than it keeps, or else with probability exp(-change / T); T falls from 0.6 by 3% every n / 2
# moves to 0.05, then starts again from the best set. The fewest vertices removed seen are returned. The amount of
# search is counted in moves tried, plus a twentieth of the length of the order for each move made.
import math
import random

EFFORT = 1.0  # scales the amount of search
WORK = 400000  # moves tried at EFFORT 1, plus a twentieth of the length of the order for each move made


def _greedy(n, succ0, pred0):
    succ, pred = [set(s) for s in succ0], [set(p) for p in pred0]
    alive = set(range(n))
    removed = []

    def drop(v):
        alive.discard(v)
        for w in succ[v]:
            pred[w].discard(v)
        for w in pred[v]:
            succ[w].discard(v)

    while alive:
        stack = [v for v in alive if not succ[v] or not pred[v]]
        while stack:
            v = stack.pop()
            if v in alive:
                near = succ[v] | pred[v]
                drop(v)
                stack += [w for w in near if w in alive and (not succ[w] or not pred[w])]
        if alive:
            v = max(alive, key=lambda v: (len(pred[v]) * len(succ[v]), -v))
            drop(v)
            removed.append(v)
    return removed


def _order(n, succ, removed):
    """The kept vertices in an order where every kept arc goes forward."""
    out = set(removed)
    before = [0] * n
    for u in range(n):
        if u not in out:
            for v in succ[u]:
                if v not in out:
                    before[v] += 1
    ready = [v for v in range(n) if v not in out and not before[v]]
    order = []
    while ready:
        u = ready.pop()
        order.append(u)
        for v in succ[u]:
            if v not in out:
                before[v] -= 1
                if not before[v]:
                    ready.append(v)
    return order


def cut(n, arcs, seed):
    rng = random.Random(seed)
    succ, pred = [set() for _ in range(n)], [set() for _ in range(n)]
    for u, v in arcs:
        succ[u].add(v)
        pred[v].add(u)
    succ, pred = [sorted(s) for s in succ], [sorted(p) for p in pred]
    removed = _greedy(n, succ, pred)
    order = _order(n, succ, removed)
    pos = [-1] * n
    for i, v in enumerate(order):
        pos[v] = i
    out = list(removed)  # the removed vertices, with their places in this list
    where = {v: i for i, v in enumerate(out)}
    best = list(out)
    work = 0
    level = max(1, n // 2)

    def take(v):
        i = where.pop(v)
        last = out.pop()
        if last != v:
            out[i] = last
            where[last] = i

    def put(v):
        where[v] = len(out)
        out.append(v)

    T, tried = 0.6, 0
    while work < EFFORT * WORK and out:
        work += 1
        tried += 1
        if tried % level == 0:
            T *= 0.97
            if T < 0.05:  # start again from the best set
                T = 0.6
                order = _order(n, succ, best)
                pos = [-1] * n
                for i, u in enumerate(order):
                    pos[u] = i
                out = list(best)
                where = {u: i for i, u in enumerate(out)}
                continue
        v = out[rng.randrange(len(out))]
        ins = [pos[u] for u in pred[v] if pos[u] >= 0]
        outs = [pos[w] for w in succ[v] if pos[w] >= 0]
        after = max(ins) + 1 if ins else 0
        before = min(outs) if outs else len(order)
        lose_after = [order[p] for p in outs if p < after]
        lose_before = [order[p] for p in ins if p >= before]
        if len(lose_after) < len(lose_before) or (len(lose_after) == len(lose_before) and rng.random() < 0.5):
            at, lose = after, lose_after
        else:
            at, lose = before, lose_before
        change = len(lose) - 1
        if change > 0 and rng.random() >= math.exp(-change / T):
            continue
        work += len(order) / 20
        gone = set(lose)
        order = [u for u in order[:at] if u not in gone] + [v] + [u for u in order[at:] if u not in gone]
        for u in lose:
            pos[u] = -1
            put(u)
        take(v)
        for i, u in enumerate(order):
            pos[u] = i
        if len(out) < len(best):
            best = list(out)
    return best
