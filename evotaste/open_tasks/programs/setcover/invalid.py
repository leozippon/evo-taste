# Invalid: Chvatal's greedy that stops once 99% of the elements are covered (a plausible shortcut). It never takes a
# set that would cover the last uncovered elements, so some element is left uncovered on every instance.
import heapq


def cover(n, sets, costs, seed):
    covered, left = [False] * n, n
    heap = [(costs[j] / len(s), j) for j, s in enumerate(sets)]
    heapq.heapify(heap)
    chosen = []
    while heap and left > max(1, n // 100):
        ratio, j = heapq.heappop(heap)
        k = sum(not covered[e] for e in sets[j])
        if k == 0 or k == left:
            continue
        if costs[j] / k > ratio:
            heapq.heappush(heap, (costs[j] / k, j))
            continue
        chosen.append(j)
        for e in sets[j]:
            if not covered[e]:
                covered[e] = True
                left -= 1
    return chosen
