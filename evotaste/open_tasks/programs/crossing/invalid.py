# Invalid: every layer ordered by the mean number of the vertices it is joined to in the layer above, but returned as
# each vertex's place in its layer instead of the vertices in order (a plausible misreading of the answer), with
# vertices of equal means given the same place, so some layer repeats a number.
def arrange(layers, edges, seed):
    up = [[[] for _ in range(w)] for w in layers]
    for l, u, v in edges:
        up[l + 1][v].append(u)
    out = []
    for l, w in enumerate(layers):
        mean = [sum(up[l][v]) / len(up[l][v]) if up[l][v] else 0 for v in range(w)]
        ranks = sorted(set(mean))
        out.append([ranks.index(m) for m in mean])
    return out
