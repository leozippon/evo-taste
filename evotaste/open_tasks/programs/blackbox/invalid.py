# Invalid: random search that returns the least value of f it found instead of the point (a plausible misreading of
# what to return).
import random


def minimize(f, dimension, lower, upper, budget, seed):
    rng = random.Random(seed)
    return min(f([rng.uniform(lower, upper) for _ in range(dimension)]) for _ in range(budget))
