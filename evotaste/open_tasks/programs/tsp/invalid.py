# Invalid: the nearest-neighbour tour with the first point repeated at the end to close it (a plausible misreading of
# what to return), so one index appears twice.
import math


def tour(points, seed):
    left = set(range(1, len(points)))
    order = [0]
    while left:
        a = points[order[-1]]
        order.append(min(left, key=lambda b: (math.dist(a, points[b]), b)))
        left.remove(order[-1])
    return order + [0]
