# Standard: the insertion heuristic of Nawaz, Enscore and Ham: jobs by total processing time, most work first, each
# inserted where it gives the partial order the smallest makespan (all positions evaluated at once from the partial
# order's heads and tails, as Taillard proposed).
def _best_position(times, seq, x):
    m, n = len(times[0]), len(seq)
    head = [[0] * m for _ in range(n + 1)]  # head[i][k]: when the first i jobs finish on machine k
    for i, j in enumerate(seq):
        prev, row, p, t = head[i], head[i + 1], times[j], 0
        for k in range(m):
            t = max(t, prev[k]) + p[k]
            row[k] = t
    tail = [[0] * m for _ in range(n + 1)]  # tail[i][k]: the time the jobs from i on need from machine k to the end
    for i in range(n - 1, -1, -1):
        nxt, row, p, t = tail[i + 1], tail[i], times[seq[i]], 0
        for k in range(m - 1, -1, -1):
            t = max(t, nxt[k]) + p[k]
            row[k] = t
    px, best = times[x], None
    for i in range(n + 1):
        h, q, t, span = head[i], tail[i], 0, 0
        for k in range(m):
            t = max(t, h[k]) + px[k]
            span = max(span, t + q[k])
        if best is None or span < best[1]:
            best = (i, span)
    return best


def order(times, seed):
    seq = []
    for j in sorted(range(len(times)), key=lambda j: -sum(times[j])):
        seq.insert(_best_position(times, seq, j)[0], j)
    return seq
