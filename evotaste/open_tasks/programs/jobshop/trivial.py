# Trivial: the jobs one after another, each operation as soon as the one before it ends.
def schedule(jobs, seed):
    t, start = 0, []
    for job in jobs:
        row = []
        for machine, d in job:
            row.append(t)
            t += d
        start.append(row)
    return start
