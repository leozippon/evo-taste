# Invalid: the vertices around a circle, with the coordinates left as floats (a plausible slip).
import math


def draw(n, edges, size, seed):
    r = size / 2 - 1
    return [[size / 2 + r * math.cos(2 * math.pi * i / n), size / 2 + r * math.sin(2 * math.pi * i / n)]
            for i in range(n)]
