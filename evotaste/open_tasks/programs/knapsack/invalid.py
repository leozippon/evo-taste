# Invalid: greedy by efficiency that returns a 0/1 vector over the items instead of the indices of the items taken (a
# plausible misreading of what to return), which repeats the indices 0 and 1.
def choose(values, weights, capacities, seed):
    def efficiency(j):
        return values[j] / sum(w / c for w, c in zip(weights[j], capacities))

    left = list(capacities)
    taken = [0] * len(values)
    for j in sorted(range(len(values)), key=efficiency, reverse=True):
        if all(a <= b for a, b in zip(weights[j], left)):
            taken[j] = 1
            left = [b - a for a, b in zip(weights[j], left)]
    return taken
