# Standard: the signs one at a time, each chosen to make the energy of the sequence so far least (the first 1, and 1 on
# a tie).
def signs(n, weights, seed):
    s = [1]
    c = [0] * n  # the correlations of the sequence so far
    for i in range(1, n):
        energies = [sum(weights[k - 1] * (c[k] + x * s[i - k]) ** 2 for k in range(1, i + 1)) for x in (1, -1)]
        x = 1 if energies[0] <= energies[1] else -1
        for k in range(1, i + 1):
            c[k] += x * s[i - k]
        s.append(x)
    return s
