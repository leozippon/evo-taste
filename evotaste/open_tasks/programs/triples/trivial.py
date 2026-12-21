# Trivial: the items of the same number together, [i, i, i].
def match(ab, ac, bc, seed):
    return [[i, i, i] for i in range(len(ab))]
