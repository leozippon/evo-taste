# Strong: the consensus string, then an iterated local search on the sum of BASE ** distance over the strings (which
# weighs the farthest strings most): each step changes the one letter that lowers that sum the most (all changes
# evaluated at once), random letters as kicks when none does, and the string of the least largest distance kept.
import numpy as np

EFFORT = 1.0  # scales the number of steps
STEPS = 3000
BASE = 3.0


def closest(strings, alphabet, seed):
    rng = np.random.default_rng(seed)
    index = {a: k for k, a in enumerate(alphabet)}
    s = np.array([[index[a] for a in t] for t in strings])
    n, length = s.shape
    k = len(alphabet)
    onehot = (s[:, :, None] == np.arange(k)).reshape(n, length * k).astype(float)
    counts = onehot.sum(0).reshape(length, k)
    c = np.argmax(counts, axis=1)  # the consensus (first letter on a tie)
    d = (s != c).sum(1)
    best, best_key = c.copy(), (d.max(), d.sum())
    positions = np.arange(length)
    for _ in range(int(EFFORT * STEPS)):
        u = BASE ** (d - d.max()).astype(float)
        m = (u @ onehot).reshape(length, k)  # m[p, a]: the weight of the strings with letter a at position p
        delta = (BASE - 1) * m[positions, c][:, None] + (1 / BASE - 1) * m
        delta[positions, c] = np.inf
        p, a = divmod(int(np.argmin(delta)), k)
        if delta[p, a] >= -1e-12:  # no change lowers the sum: kick
            p = int(rng.integers(length))
            a = int(rng.integers(k - 1))
            a += a >= c[p]
        d += (s[:, p] == c[p]).astype(int) - (s[:, p] == a)
        c[p] = a
        key = (d.max(), d.sum())
        if key < best_key:
            best, best_key = c.copy(), key
    return "".join(alphabet[a] for a in best)
