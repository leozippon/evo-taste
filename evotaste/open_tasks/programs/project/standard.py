# Standard: the serial schedule generation scheme with the latest-finish-time priority: among the activities whose
# predecessors are all scheduled, take the one that must finish earliest in the schedule without resources (backward
# from the critical path's length), and start it at the earliest time its predecessors and the resources allow.
import numpy as np


def schedule(durations, demands, capacities, predecessors, seed):
    n = len(durations)
    d = np.array(durations)
    need = np.array(demands)
    cap = np.array(capacities)
    successors = [[] for _ in range(n)]
    for j, before in enumerate(predecessors):
        for i in before:
            successors[i].append(j)
    early = [0] * n
    for j in range(n):
        early[j] = max((early[i] + durations[i] for i in predecessors[j]), default=0)
    horizon = max(early[j] + durations[j] for j in range(n))
    late = [0] * n  # latest finish times
    for j in reversed(range(n)):
        late[j] = min((late[k] - durations[k] for k in successors[j]), default=horizon)
    profile = np.zeros((int(d.sum()) + 1, len(cap)), int)
    start = [None] * n
    waiting = [len(p) for p in predecessors]
    ready = [j for j in range(n) if not waiting[j]]
    while ready:
        j = min(ready, key=lambda j: (late[j], j))
        ready.remove(j)
        t = max((start[i] + durations[i] for i in predecessors[j]), default=0)
        fits = np.all(profile + need[j] <= cap, axis=1)
        bad = np.concatenate([[0], np.cumsum(~fits)])
        windows = bad[d[j]:] - bad[:len(bad) - d[j]]
        t += int(np.argmax(windows[t:] == 0))
        profile[t:t + d[j]] += need[j]
        start[j] = t
        for k in successors[j]:
            waiting[k] -= 1
            if not waiting[k]:
                ready.append(k)
    return start
