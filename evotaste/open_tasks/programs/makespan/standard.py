# Standard: longest processing time first, each job to the least loaded machine.
import heapq


def schedule(durations, machines, seed):
    heap = [(0, k) for k in range(machines)]
    machine = [0] * len(durations)
    for i in sorted(range(len(durations)), key=lambda i: -durations[i]):
        load, k = heapq.heappop(heap)
        machine[i] = k
        heapq.heappush(heap, (load + durations[i], k))
    return machine
