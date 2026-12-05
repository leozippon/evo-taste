# Trivial: every customer served by a vehicle of its own.
def routes(points, demands, capacity, seed):
    return [[c] for c in range(1, len(points))]
