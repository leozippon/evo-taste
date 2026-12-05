# Standard: the active schedule of Giffler and Thompson with the rule "most work remaining": among the next operations
# of the jobs, find the one that could end first; of the operations on its machine that could start before that end,
# schedule the one whose job has the most work left, as early as possible.
def schedule(jobs, seed):
    n = len(jobs)
    nxt = [0] * n  # next operation of each job
    ready = [0] * n  # when each job's previous operation ends
    free = {}  # when each machine is free
    left = [sum(d for _, d in job) for job in jobs]
    start = [[0] * len(job) for job in jobs]
    for _ in range(sum(len(job) for job in jobs)):
        cand = [j for j in range(n) if nxt[j] < len(jobs[j])]
        est = {j: max(ready[j], free.get(jobs[j][nxt[j]][0], 0)) for j in cand}
        first = min(cand, key=lambda j: (est[j] + jobs[j][nxt[j]][1], j))
        machine = jobs[first][nxt[first]][0]
        end = est[first] + jobs[first][nxt[first]][1]
        conflict = [j for j in cand if jobs[j][nxt[j]][0] == machine and est[j] < end]
        j = min(conflict, key=lambda j: (-left[j], j))
        machine, d = jobs[j][nxt[j]]
        s = est[j]
        start[j][nxt[j]] = s
        ready[j] = free[machine] = s + d
        left[j] -= d
        nxt[j] += 1
    return start
