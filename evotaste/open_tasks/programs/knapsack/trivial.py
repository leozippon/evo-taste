# Trivial: the items in the given order, each taken if it still fits.
def choose(values, weights, capacities, seed):
    left = list(capacities)
    taken = []
    for j, w in enumerate(weights):
        if all(a <= b for a, b in zip(w, left)):
            taken.append(j)
            left = [b - a for a, b in zip(w, left)]
    return taken
