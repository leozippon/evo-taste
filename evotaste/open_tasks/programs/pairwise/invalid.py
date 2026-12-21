# Invalid: row r gives every factor level r, beyond the levels a factor has once r is large (a plausible slip that
# forgets that factors have different numbers of levels).
def design(levels, size, interactions, seed):
    return [[r] * len(levels) for r in range(size)]
