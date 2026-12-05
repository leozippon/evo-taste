# Standard: the apparent tardiness cost rule of Vepsalainen and Morton: each time the machine is free, the job of the
# highest priority (weight over duration, discounted exponentially by its slack relative to the mean duration) next.
import math


def sequence(durations, due, weights, seed):
    k = 2.0
    mean = sum(durations) / len(durations)
    left = set(range(len(durations)))
    now, order = 0, []
    while left:
        j = max(left, key=lambda j: (weights[j] / durations[j]
                                     * math.exp(-max(0, due[j] - durations[j] - now) / (k * mean)), -j))
        left.remove(j)
        order.append(j)
        now += durations[j]
    return order
