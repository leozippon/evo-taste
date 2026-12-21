# Strong: a memetic tabu search (after Gallardo, Cotta and Fernandez). A population of random sequences, each improved
# by tabu search; then again and again a child of two parents (cut at one point, a few signs changed) is improved the
# same way and replaces the worst member if it is better and new. The tabu search makes the best single sign change
# that is not tabu (or that beats the best energy seen), and keeps that sign for a few steps. Every sign change is
# weighed at once with NumPy: changing sign i changes C_k by -2 s_i (s_(i+k) + s_(i-k)). The search continues as long
# as the budget lasts, so a longer run extends a shorter one. The amount of search is counted in tabu steps, each
# weighing n * n + 6600.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 1.7e8  # n * n + 6600 per tabu step
POPULATION = 8


def signs(n, weights, seed):
    rng = random.Random(seed)
    w = np.array(weights, dtype=np.int64)
    shifts = np.arange(1, n)
    after = np.arange(n)[:, None] + shifts + n  # s_(i+k) and s_(i-k) in a copy padded by n zeros on each side
    before = np.arange(n)[:, None] - shifts + n
    padded = np.zeros(3 * n, dtype=np.int64)

    def correlations(s):
        return np.array([int(s[:n - k] @ s[k:]) for k in range(1, n)], dtype=np.int64)

    budget = [EFFORT * WORK]

    def tabu(s):
        s = s.copy()
        c = correlations(s)
        energy = int(w @ (c * c))
        best, best_s = energy, s.copy()
        steps = rng.randint(n // 2, 3 * n // 2)
        until = np.zeros(n, dtype=np.int64)
        for step in range(1, steps + 1):
            if budget[0] <= 0:
                break
            budget[0] -= n * n + 6600
            padded[n:2 * n] = s
            d = -2 * s[:, None] * (padded[after] + padded[before])
            change = ((2 * c + d) * d) @ w
            allowed = (until < step) | (energy + change < best)
            if not allowed.any():
                continue
            i = int(np.flatnonzero(allowed)[np.argmin(change[allowed])])
            c += d[i]
            s[i] = -s[i]
            energy += int(change[i])
            until[i] = step + rng.randint(1, max(1, steps // 10)) + steps // 10
            if energy < best:
                best, best_s = energy, s.copy()
        return best, best_s

    def random_signs():
        return np.array([rng.choice((1, -1)) for _ in range(n)], dtype=np.int64)

    population = [tabu(random_signs()) for _ in range(POPULATION)]
    while budget[0] > 0:
        a, b = (min(rng.sample(population, 2), key=lambda m: m[0])[1] for _ in range(2))
        cut = rng.randint(1, n - 1)
        child = np.concatenate([a[:cut], b[cut:]])
        for i in range(n):
            if rng.random() < 1 / n:
                child[i] = -child[i]
        energy, child = tabu(child)
        worst = max(range(POPULATION), key=lambda j: population[j][0])
        if energy < population[worst][0] and all(not np.array_equal(child, m[1]) for m in population):
            population[worst] = (energy, child)
    return [int(x) for x in min(population, key=lambda m: m[0])[1]]
