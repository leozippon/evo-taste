# Invalid: every operation as soon as its job's previous operation ends, ignoring that a machine runs one operation at
# a time (a plausible misreading of the constraints), so operations overlap on some machine.
def schedule(jobs, seed):
    start = []
    for job in jobs:
        t, row = 0, []
        for machine, d in job:
            row.append(t)
            t += d
        start.append(row)
    return start
