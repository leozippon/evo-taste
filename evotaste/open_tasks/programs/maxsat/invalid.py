# Invalid: each variable to the sign it has more often (by weight), returned as booleans instead of the integers 0 and 1
# (a plausible misreading of what to return).
def assign(n, clauses, weights, seed):
    lean = [0] * (n + 1)
    for clause, w in zip(clauses, weights):
        for x in clause:
            lean[abs(x)] += w if x > 0 else -w
    return [lean[v] >= 0 for v in range(1, n + 1)]
