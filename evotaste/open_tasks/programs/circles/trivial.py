# Trivial: a square grid of cells as wide as the largest circle, one circle at the centre of each cell, in order.
import math


def pack(radii, seed):
    cell = 2 * max(radii)
    k = math.ceil(math.sqrt(len(radii)))
    return [[(i % k + 0.5) * cell, (i // k + 0.5) * cell] for i in range(len(radii))]
