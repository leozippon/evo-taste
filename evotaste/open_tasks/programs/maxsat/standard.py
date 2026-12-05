# Standard: Johnson's algorithm: the variables in turn, each set to the value that satisfies the larger weight of the
# clauses not yet satisfied, a clause counting its weight halved for every literal of it still unset.
def assign(n, clauses, weights, seed):
    occurs = [[] for _ in range(n + 1)]
    for c, clause in enumerate(clauses):
        for x in clause:
            occurs[abs(x)].append((c, x > 0))
    unset = [len(clause) for clause in clauses]
    done = [False] * len(clauses)
    truth = [0] * n
    for v in range(1, n + 1):
        lean = 0.0
        for c, positive in occurs[v]:
            if not done[c]:
                share = weights[c] / 2 ** unset[c]
                lean += share if positive else -share
        value = 1 if lean > 0 else 0
        truth[v - 1] = value
        for c, positive in occurs[v]:
            if positive == (value == 1):
                done[c] = True
            unset[c] -= 1
    return truth
