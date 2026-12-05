# Strong: Johnson's algorithm, then a weighted WalkSAT search: each step takes a random unsatisfied clause and flips
# one of its variables, the one whose flip leaves the least weight newly unsatisfied (a random one with a small
# probability, or always when a flip breaks nothing); the assignment with the least unsatisfied weight is kept.
import random

EFFORT = 1.0  # scales the number of flips
FLIPS = 60000
NOISE = 0.2


def _johnson(n, clauses, weights, occurs):
    unset = [len(clause) for clause in clauses]
    done = [False] * len(clauses)
    truth = [False] * (n + 1)
    for v in range(1, n + 1):
        lean = 0.0
        for c, positive in occurs[v]:
            if not done[c]:
                share = weights[c] / 2 ** unset[c]
                lean += share if positive else -share
        truth[v] = lean > 0
        for c, positive in occurs[v]:
            if positive == truth[v]:
                done[c] = True
            unset[c] -= 1
    return truth


def assign(n, clauses, weights, seed):
    rng = random.Random(seed)
    occurs = [[] for _ in range(n + 1)]
    for c, clause in enumerate(clauses):
        for x in clause:
            occurs[abs(x)].append((c, x > 0))
    truth = _johnson(n, clauses, weights, occurs)
    true_count = [sum(truth[abs(x)] == (x > 0) for x in clause) for clause in clauses]
    unsat, where = [], [-1] * len(clauses)  # the unsatisfied clauses, and each one's place in that list
    for c, k in enumerate(true_count):
        if k == 0:
            where[c] = len(unsat)
            unsat.append(c)
    cost = sum(weights[c] for c in unsat)
    best, best_cost = list(truth), cost

    def breaks(v):
        """The weight of the clauses that flipping v leaves unsatisfied."""
        return sum(weights[c] for c, positive in occurs[v] if true_count[c] == 1 and positive == truth[v])

    for _ in range(int(EFFORT * FLIPS)):
        if not unsat:
            break
        clause = clauses[unsat[rng.randrange(len(unsat))]]
        scored = [(breaks(abs(x)), abs(x)) for x in clause]
        least = min(scored)
        v = least[1] if least[0] == 0 or rng.random() >= NOISE else abs(rng.choice(clause))
        truth[v] = not truth[v]
        for c, positive in occurs[v]:
            if positive == truth[v]:
                true_count[c] += 1
                if true_count[c] == 1:  # newly satisfied: out of the list
                    last = unsat.pop()
                    if last != c:
                        unsat[where[c]] = last
                        where[last] = where[c]
                    where[c] = -1
                    cost -= weights[c]
            else:
                true_count[c] -= 1
                if true_count[c] == 0:
                    where[c] = len(unsat)
                    unsat.append(c)
                    cost += weights[c]
        if cost < best_cost:
            best, best_cost = list(truth), cost
    return [int(t) for t in best[1:]]
