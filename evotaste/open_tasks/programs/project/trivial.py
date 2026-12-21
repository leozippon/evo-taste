# Trivial: the activities one after another in index order (predecessors are numbered below their successors).
def schedule(durations, demands, capacities, predecessors, seed):
    start, now = [], 0
    for d in durations:
        start.append(now)
        now += d
    return start
