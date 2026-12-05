# Standard: greedy opening (Kuehn and Hamburger): open the facility of the least total cost alone, then keep opening
# the facility that lowers the total cost the most while one does; every customer to its cheapest open facility.
import numpy as np


def serve(opening, costs, seed):
    f, C = np.array(opening, float), np.array(costs, float)
    chosen = [int(np.argmin(f + C.sum(1)))]
    d = C[chosen[0]].copy()
    while True:
        gain = np.maximum(d[None, :] - C, 0).sum(1) - f
        gain[chosen] = -np.inf
        i = int(np.argmax(gain))
        if gain[i] <= 0:
            break
        chosen.append(i)
        d = np.minimum(d, C[i])
    return [chosen[k] for k in np.argmin(C[chosen], axis=0).tolist()]
