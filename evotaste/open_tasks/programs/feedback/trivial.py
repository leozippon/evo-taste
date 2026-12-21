# Trivial: remove every vertex that both has an arc entering it and one leaving it; each kept arc then leaves a vertex
# no arc enters, so no cycle remains.
def cut(n, arcs, seed):
    into, out = [False] * n, [False] * n
    for u, v in arcs:
        out[u] = into[v] = True
    return [v for v in range(n) if into[v] and out[v]]
