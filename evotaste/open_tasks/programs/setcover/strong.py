# Strong: Chvatal's greedy with redundant sets removed, then an iterated destroy-and-repair search: drop a few random
# sets of the cover, cover what they left uncovered greedily with randomly perturbed costs, remove redundant sets, and
# accept the cover when it costs no more; keep the best.
import collections
import heapq
import random

EFFORT = 1.0  # scales the number of rounds
ROUNDS = 3000


def cover(n, sets, costs, seed):
    rng = random.Random(seed)
    containing = [[] for _ in range(n)]
    for j, s in enumerate(sets):
        for e in s:
            containing[e].append(j)
    count = [0] * n  # how many chosen sets contain each element

    def add(j, chosen):
        chosen.add(j)
        for e in sets[j]:
            count[e] += 1

    def repair(chosen, noise):
        """Cover the uncovered elements greedily, by cost (times a random factor) per newly covered element."""
        uncovered = [e for e in range(n) if count[e] == 0]
        new = collections.Counter(j for e in uncovered for j in containing[e])  # uncovered elements per set
        factor = {}
        heap = []
        for j in {j for e in uncovered for j in containing[e]}:
            factor[j] = costs[j] * (1 + noise * rng.random())
            heap.append((factor[j] / new[j], j))
        heapq.heapify(heap)
        left = len(uncovered)
        while left:
            ratio, j = heapq.heappop(heap)
            new = sum(count[e] == 0 for e in sets[j])
            if new == 0:
                continue
            if factor[j] / new > ratio:
                heapq.heappush(heap, (factor[j] / new, j))
                continue
            left -= new
            add(j, chosen)

    def prune(chosen):
        """Remove sets all of whose elements are covered twice, the most expensive first."""
        for j in sorted(chosen, key=lambda j: -costs[j]):
            if all(count[e] > 1 for e in sets[j]):
                chosen.discard(j)
                for e in sets[j]:
                    count[e] -= 1

    chosen = set()
    repair(chosen, 0.0)
    prune(chosen)
    cur_cost = sum(costs[j] for j in chosen)
    best, best_cost = set(chosen), cur_cost
    for _ in range(int(EFFORT * ROUNDS)):
        trial = set(chosen)
        for j in rng.sample(sorted(trial), min(len(trial), rng.randint(2, 6))):
            trial.discard(j)
            for e in sets[j]:
                count[e] -= 1
        repair(trial, 0.3)
        prune(trial)
        cost = sum(costs[j] for j in trial)
        if cost <= cur_cost:
            chosen, cur_cost = trial, cost
            if cost < best_cost:
                best, best_cost = set(trial), cost
        else:  # back to the current cover
            count = [0] * n
            for j in chosen:
                for e in sets[j]:
                    count[e] += 1
    return sorted(best)
