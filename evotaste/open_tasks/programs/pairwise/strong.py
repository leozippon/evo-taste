# Strong: the standard program's rows, then simulated annealing over single cells. Every pair of levels of two factors
# has a number: how many rows cover it; changing the level of one factor in one row changes one pair with each other
# factor, so its effect on the uncovered weight is counted at once. Each round anneals from the best rows so far, at
# temperatures from HOT down to COLD times the mean weight of an interaction; the first round is the whole search at
# EFFORT 1. The best rows seen are returned. The amount of search is counted in pairs looked at, each move
# weighing 17 more for its own work.
import math
import random

EFFORT = 1.0  # scales the amount of search
WORK = 5000000  # pairs looked at in a round
HOT, COLD = 1.0, 0.05  # the temperatures at the start and end of a round, in mean weights


def start_rows(levels, size, interactions):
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
        for i in range(k):
            for j in range(k):
                weight.pop((i, row[i], j, row[j]), None)
        rows.append(row)
    return rows


def design(levels, size, interactions, seed):
    rng = random.Random(seed)
    k = len(levels)
    # the pairs of levels of factors i < j numbered from base[i][j]: base + a * levels[j] + b
    base, total = [[0] * k for _ in range(k)], 0
    for i in range(k):
        for j in range(i + 1, k):
            base[i][j] = total
            total += levels[i] * levels[j]
    weight = [0] * total
    for i, a, j, b, w in interactions:
        weight[base[i][j] + a * levels[j] + b] = w
    # for each factor i, each other factor j with the number of (i at a, j at b) as start + a * ma + b * mb
    others = [[(j, base[i][j], levels[j], 1) if i < j else (j, base[j][i], 1, levels[i]) for j in range(k) if j != i]
              for i in range(k)]
    rows = start_rows(levels, size, interactions)
    count = [0] * total
    for row in rows:
        for i in range(k):
            for j, start, ma, mb in others[i]:
                if i < j:
                    count[start + row[i] * ma + row[j] * mb] += 1
    uncovered = sum(w for w, c in zip(weight, count) if c == 0)
    best, best_rows = uncovered, [list(row) for row in rows]
    mean = sum(w for _, _, _, _, w in interactions) / max(1, len(interactions))
    hot, cold = mean * HOT, mean * COLD
    cells = [(r, i) for r in range(size) for i in range(k)]
    work, end = 0, EFFORT * WORK
    while work < end:
        rows = [list(row) for row in best_rows]
        count = [0] * total
        for row in rows:
            for i in range(k):
                for j, start, ma, mb in others[i]:
                    if i < j:
                        count[start + row[i] * ma + row[j] * mb] += 1
        uncovered = best
        done = 0
        while done < WORK and work + done < end:
            temperature = hot * (cold / hot) ** (done / WORK)
            r, i = cells[rng.randrange(len(cells))]
            row = rows[r]
            a = row[i]
            b = rng.randrange(levels[i] - 1)
            b += b >= a
            change = 0
            for j, start, ma, mb in others[i]:
                c = start + row[j] * mb
                if count[c + a * ma] == 1:
                    change += weight[c + a * ma]
                if count[c + b * ma] == 0:
                    change -= weight[c + b * ma]
            done += k + 17
            if change > 0 and rng.random() >= math.exp(-change / temperature):
                continue
            for j, start, ma, mb in others[i]:
                c = start + row[j] * mb
                count[c + a * ma] -= 1
                count[c + b * ma] += 1
            row[i] = b
            uncovered += change
            if uncovered < best:
                best, best_rows = uncovered, [list(row) for row in rows]
        work += done
    return best_rows
