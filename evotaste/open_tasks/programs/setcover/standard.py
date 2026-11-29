# Standard: Chvatal's greedy, each time the set of least cost per element it newly covers.
import heapq


def cover(n, sets, costs, seed):
    covered, left = [False] * n, n
    heap = [(costs[j] / len(s), j) for j, s in enumerate(sets)]
    heapq.heapify(heap)
    chosen = []
    while left:
        ratio, j = heapq.heappop(heap)
        k = sum(not covered[e] for e in sets[j])
        if k == 0:
            continue
        if costs[j] / k > ratio:  # its ratio has grown since it was pushed: push it back with the current one
            heapq.heappush(heap, (costs[j] / k, j))
            continue
        chosen.append(j)
        for e in sets[j]:
            if not covered[e]:
                covered[e] = True
                left -= 1
    return chosen
