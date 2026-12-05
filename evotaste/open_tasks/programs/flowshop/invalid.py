# Invalid: the jobs by total processing time, most work first, numbered from 1 (a plausible off-by-one), so one job
# number is out of range.
def order(times, seed):
    return [j + 1 for j in sorted(range(len(times)), key=lambda j: -sum(times[j]))]
