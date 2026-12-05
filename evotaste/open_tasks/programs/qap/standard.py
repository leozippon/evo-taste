# Standard: pairwise exchange (as in CRAFT): from facility i at location i, apply the exchange of two facilities'
# locations that lowers the cost the most, while one does.
import numpy as np


def locate(flow, distance, seed):
    a = np.asarray(flow, float)
    b = np.asarray(distance, float)
    p = np.arange(len(a))
    while True:
        bp = b[np.ix_(p, p)]
        m = a @ bp
        dm = np.diag(m)
        delta = 2 * (m + m.T - dm[:, None] - dm[None, :] + 2 * a * bp)  # exchanging the locations of r and s
        r, s = divmod(int(np.argmin(delta)), len(a))
        if delta[r, s] >= 0:
            return p.tolist()
        p[r], p[s] = p[s], p[r]
