# Trivial: the operations in index order (every job's first operation, then every job's second, and so on), each
# started as early as its job and its machine allow: a valid schedule that decides nothing.
def schedule(jobs, seed):
    ready, free = [0] * len(jobs), {}
    start = [[0] * len(job) for job in jobs]
    for o in range(max(map(len, jobs))):
        for j, job in enumerate(jobs):
            if o < len(job):
                m, d = job[o]
                s = max(ready[j], free.get(m, 0))
                start[j][o] = s
                ready[j] = free[m] = s + d
    return start
