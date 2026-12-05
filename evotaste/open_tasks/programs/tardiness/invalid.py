# Invalid: earliest due date first that returns the jobs' due dates in that order instead of their indices (a plausible
# misreading of what to return).
def sequence(durations, due, weights, seed):
    return sorted(due)
