# Invalid: longest processing time first with the machines numbered from 1 (a plausible off-by-one), so one machine
# number is out of range.
import heapq


def schedule(durations, machines, seed):
    heap = [(0, k) for k in range(1, machines + 1)]
    machine = [0] * len(durations)
    for i in sorted(range(len(durations)), key=lambda i: -durations[i]):
        load, k = heapq.heappop(heap)
        machine[i] = k
        heapq.heappush(heap, (load + durations[i], k))
    return machine
