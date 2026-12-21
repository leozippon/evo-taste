# Trivial: every point joined to the point nearest the corner (0, 0), the one of least x + y.
def span(points, weights, seed):
    c = min(range(len(points)), key=lambda i: points[i][0] + points[i][1])
    parent = [c] * len(points)
    parent[0] = -1
    if c != 0:
        parent[c] = 0
    return parent
