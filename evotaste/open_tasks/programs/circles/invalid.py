# Invalid: a square grid of cells as wide as the average circle (a plausible misreading of the radii as interchangeable),
# so the larger circles overlap their neighbours.
import math


def pack(radii, seed):
    cell = 2 * sum(radii) / len(radii)
    k = math.ceil(math.sqrt(len(radii)))
    return [[(i % k + 0.5) * cell, (i // k + 0.5) * cell] for i in range(len(radii))]
