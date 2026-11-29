# Trivial: the centre of the box, without calling f.
def minimize(f, dimension, lower, upper, budget, seed):
    return [(lower + upper) / 2] * dimension
