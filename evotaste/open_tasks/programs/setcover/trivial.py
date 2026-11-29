# Trivial: for each element in turn that is not yet covered, the first set that contains it.
def cover(n, sets, costs, seed):
    first = [None] * n
    for j, s in enumerate(sets):
        for e in s:
            if first[e] is None:
                first[e] = j
    chosen, covered = [], [False] * n
    for e in range(n):
        if not covered[e]:
            chosen.append(first[e])
            for x in sets[first[e]]:
                covered[x] = True
    return chosen
