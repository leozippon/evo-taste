# Trivial: one power for all points, the least with which they form one network: lines are added from the shortest up
# until every point is joined to every other, and the square of the last line's length is everyone's power.
def transmit(points, seed):
    n = len(points)
    root = list(range(n))

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    pairs = sorted(((points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2, i, j)
                   for i in range(n) for j in range(i + 1, n))
    groups, common = n, 0
    for d, i, j in pairs:
        if groups == 1:
            break
        if find(i) != find(j):
            root[find(i)] = find(j)
            groups -= 1
            common = d
    return [common] * n
