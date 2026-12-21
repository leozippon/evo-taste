# Standard: the barycentre heuristic of Sugiyama, Tagawa and Toda: sweep down the layers, ordering each by the mean
# position of its vertices' neighbours in the layer above (a vertex without one keeps its position), then up, ordering
# by the neighbours below; four sweeps each way, and the drawing with the fewest crossings is kept.
def _crossings(layers, edges, pos):
    total = 0
    for l in range(len(layers) - 1):
        pairs = sorted((pos[l][u], pos[l + 1][v]) for k, u, v in edges if k == l)
        for i in range(len(pairs)):
            for j in range(i):
                if pairs[j][0] < pairs[i][0] and pairs[j][1] > pairs[i][1]:
                    total += 1
    return total


def arrange(layers, edges, seed):
    up = [[[] for _ in range(w)] for w in layers]  # neighbours in the layer above
    down = [[[] for _ in range(w)] for w in layers]  # neighbours in the layer below
    for l, u, v in edges:
        down[l][u].append(v)
        up[l + 1][v].append(u)
    order = [list(range(w)) for w in layers]

    def positions():
        return [{v: i for i, v in enumerate(row)} for row in order]

    best, best_count = [list(row) for row in order], _crossings(layers, edges, positions())
    for _ in range(4):
        for sweep, near, step in ((range(1, len(layers)), up, -1), (range(len(layers) - 2, -1, -1), down, 1)):
            for l in sweep:
                pos = positions()
                key = {v: (sum(pos[l + step][x] for x in near[l][v]) / len(near[l][v]) if near[l][v] else pos[l][v],
                           pos[l][v]) for v in order[l]}
                order[l].sort(key=lambda v: key[v])
            count = _crossings(layers, edges, positions())
            if count < best_count:
                best, best_count = [list(row) for row in order], count
    return best
