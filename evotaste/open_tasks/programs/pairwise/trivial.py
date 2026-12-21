# Trivial: every row gives every factor level 0.
def design(levels, size, interactions, seed):
    return [[0] * len(levels) for _ in range(size)]
