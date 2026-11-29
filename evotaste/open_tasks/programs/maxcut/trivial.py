# Trivial: the vertices alternately on the two sides.
def cut(n, edges, seed):
    return [v % 2 for v in range(n)]
