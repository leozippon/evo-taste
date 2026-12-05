# Standard: the sweep algorithm of Gillett and Miller: the customers in order of their angle around the depot, cut into
# routes whenever the next one would exceed the capacity, then each route's order improved by 2-opt (reversing a
# stretch of it while that shortens it).
import math


def routes(points, demands, capacity, seed):
    n = len(points) - 1

    def d(a, b):
        return int(math.sqrt((points[a][0] - points[b][0]) ** 2 + (points[a][1] - points[b][1]) ** 2) + 0.5)

    x0, y0 = points[0]
    order = sorted(range(1, n + 1), key=lambda c: (math.atan2(points[c][1] - y0, points[c][0] - x0), c))
    out, route, load = [], [], 0
    for c in order:
        if load + demands[c] > capacity:
            out.append(route)
            route, load = [], 0
        route.append(c)
        load += demands[c]
    out.append(route)
    for r in out:
        improved = True
        while improved:
            improved = False
            for i in range(len(r) - 1):
                for j in range(i + 1, len(r)):
                    a, b = (r[i - 1] if i else 0), r[i]
                    c, e = r[j], (r[j + 1] if j + 1 < len(r) else 0)
                    if d(a, c) + d(b, e) < d(a, b) + d(c, e):
                        r[i:j + 1] = r[i:j + 1][::-1]
                        improved = True
    return out
