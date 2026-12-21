# Invalid: the signs written as bits, 0 for -1 (a plausible slip about the answer's form).
def signs(n, weights, seed):
    return [i % 2 for i in range(n)]
