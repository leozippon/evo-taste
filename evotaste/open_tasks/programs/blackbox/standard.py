# Standard: the (1+1) evolution strategy with the one-fifth success rule, from the centre of the box, points clipped to
# the box.
import numpy as np


def minimize(f, dimension, lower, upper, budget, seed):
    rng = np.random.default_rng(seed)
    x = np.full(dimension, (lower + upper) / 2)
    fx = f(x)
    sigma = 0.3 * (upper - lower)
    for _ in range(budget - 1):
        y = np.clip(x + sigma * rng.standard_normal(dimension), lower, upper)
        fy = f(y)
        if fy <= fx:
            x, fx = y, fy
            sigma *= np.exp(0.8 / dimension)
        else:
            sigma *= np.exp(-0.2 / dimension)
    return x.tolist()
