# Standard: the rows one at a time, each built factor by factor in the given order: the first factor takes the level
# with the most uncovered weight in all, each further one the level that covers the most uncovered weight together
# with the levels already set in the row.
def design(levels, size, interactions, seed):
    k = len(levels)
    weight = {}
    for i, a, j, b, w in interactions:
        weight[i, a, j, b] = w
        weight[j, b, i, a] = w
    rows = []
    for _ in range(size):
        row = []
        for i in range(k):
            if i == 0:
                gains = [sum(weight.get((0, a, j, b), 0) for j in range(1, k) for b in range(levels[j]))
                         for a in range(levels[0])]
            else:
                gains = [sum(weight.get((i, a, j, row[j]), 0) for j in range(i)) for a in range(levels[i])]
            row.append(gains.index(max(gains)))
        for i in range(k):  # covered: worth nothing more
            for j in range(k):
                weight.pop((i, row[i], j, row[j]), None)
        rows.append(row)
    return rows
