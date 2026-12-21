# Standard: route by route, the open route with the lowest cost per unit if it carried as much as it can (its cost
# per unit plus its fixed charge shared over the smaller of what its source has left and its sink still needs), which
# then carries that much.
import numpy as np


def ship(supplies, demands, costs, fixed, seed):
    c, f = np.array(costs, float), np.array(fixed, float)
    left, need = np.array(supplies), np.array(demands)
    amount = np.zeros(c.shape, int)
    while left.sum() > 0:
        x = np.minimum(left[:, None], need[None, :])
        unit = np.where(x > 0, c + f / np.maximum(x, 1), np.inf)
        i, j = np.unravel_index(int(np.argmin(unit)), unit.shape)
        amount[i, j] += x[i, j]
        left[i] -= x[i, j]
        need[j] -= x[i, j]
    return amount.tolist()
