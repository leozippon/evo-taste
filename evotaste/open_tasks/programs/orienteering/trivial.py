# Trivial: the places in the order given, each added at the end of the tour when the tour can still return to the
# depot within the budget.
import math


def route(points, prizes, budget, seed):
    def d(a, b):
        return math.floor(math.hypot(points[a][0] - points[b][0], points[a][1] - points[b][1]) + 0.5)

    tour, length, last = [], 0, 0
    for i in range(1, len(points)):
        if length + d(last, i) + d(i, 0) <= budget:
            tour.append(i)
            length += d(last, i)
            last = i
    return tour
