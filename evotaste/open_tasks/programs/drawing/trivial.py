# Trivial: the vertices in order around a circle.
import math


def draw(n, edges, size, seed):
    r = size / 2 - 1
    return [[round(size / 2 + r * math.cos(2 * math.pi * i / n)), round(size / 2 + r * math.sin(2 * math.pi * i / n))]
            for i in range(n)]
