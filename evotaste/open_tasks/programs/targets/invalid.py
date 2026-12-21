# Invalid: the vertices whose threshold is all their neighbours, written as a 0/1 mark per vertex instead of a list of
# vertices (a plausible slip about the answer's form).
def start(n, edges, thresholds, costs, seed):
    degree = [0] * n
    for u, v in edges:
        degree[u] += 1
        degree[v] += 1
    return [int(thresholds[v] == degree[v]) for v in range(n)]
