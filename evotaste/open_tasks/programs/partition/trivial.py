# Trivial: the vertices dealt to the parts in turn.
def partition(n, edges, k, capacity, seed):
    return [v % k for v in range(n)]
