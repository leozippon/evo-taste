# Trivial: the points paired in index order, 0 with 1, 2 with 3, and so on.
def pair(points, seed):
    return [[i, i + 1] for i in range(0, len(points), 2)]
