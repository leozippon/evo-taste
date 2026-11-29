# Standard: greedy by efficiency, value over the item's weights each taken as a share of their capacity.
def choose(values, weights, capacities, seed):
    def efficiency(j):
        return values[j] / sum(w / c for w, c in zip(weights[j], capacities))

    left = list(capacities)
    taken = []
    for j in sorted(range(len(values)), key=efficiency, reverse=True):
        if all(a <= b for a, b in zip(weights[j], left)):
            taken.append(j)
            left = [b - a for a, b in zip(weights[j], left)]
    return taken
