# Strong: CMA-ES (Hansen's covariance matrix adaptation evolution strategy, with the default population, weights and
# learning rates; samples clipped to the box; restarted with a doubled population when it stagnates) on 60% of the
# budget, then the Nelder-Mead simplex method (SciPy's) from the best point on the rest; the best point seen is
# returned.
import math

import numpy as np
from scipy.optimize import minimize as _scipy_minimize

CMA_SHARE = 0.6
STOP_SIGMA = 1e-13  # a CMA-ES run stops when its steps are this small relative to the box


class _Spent(Exception):
    pass


def _cma(f, d, lower, upper, budget, rng):
    calls = 0
    lam0 = 4 + int(3 * math.log(d))
    for restart in range(30):
        lam = lam0 * 2 ** restart
        if calls + lam > budget:
            return
        mu = lam // 2
        w = math.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w /= w.sum()
        mueff = 1 / (w ** 2).sum()
        cc = (4 + mueff / d) / (d + 4 + 2 * mueff / d)
        cs = (mueff + 2) / (d + mueff + 5)
        c1 = 2 / ((d + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((d + 2) ** 2 + mueff))
        damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (d + 1)) - 1) + cs
        chi = math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
        m = np.full(d, (lower + upper) / 2) if restart == 0 else rng.uniform(lower, upper, d)
        sigma = 0.3 * (upper - lower)
        pc, ps, b, dd, c = np.zeros(d), np.zeros(d), np.eye(d), np.ones(d), np.eye(d)
        generation = 0
        while calls + lam <= budget:
            generation += 1
            y = (rng.standard_normal((lam, d)) * dd) @ b.T
            x = np.clip(m + sigma * y, lower, upper)
            y = (x - m) / sigma  # the repaired steps
            fx = np.array([f(xi) for xi in x])
            calls += lam
            order = np.argsort(fx, kind="stable")
            ys = y[order[:mu]]
            step = w @ ys
            m = m + sigma * step
            inv_sqrt = b @ np.diag(1 / dd) @ b.T
            ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * inv_sqrt @ step
            hsig = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * generation)) / chi < 1.4 + 2 / (d + 1)
            pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * step
            c = ((1 - c1 - cmu) * c + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * c)
                 + cmu * (ys.T * w) @ ys)
            sigma *= math.exp(cs / damps * (np.linalg.norm(ps) / chi - 1))
            c = (c + c.T) / 2
            ev, b = np.linalg.eigh(c)
            dd = np.sqrt(np.maximum(ev, 1e-300))
            flat = fx[order[-1]] - fx[order[0]] < 1e-15 * abs(fx[order[0]])
            if sigma * dd.max() < STOP_SIGMA * (upper - lower) or flat:
                break


def minimize(f, dimension, lower, upper, budget, seed):
    rng = np.random.default_rng(seed)
    best = [np.full(dimension, (lower + upper) / 2), math.inf]
    calls = [0]

    def g(x):
        if calls[0] >= budget:
            raise _Spent
        calls[0] += 1
        x = np.clip(x, lower, upper)
        y = f(x)
        if y < best[1]:
            best[0], best[1] = x.copy(), y
        return y

    _cma(g, dimension, lower, upper, int(CMA_SHARE * budget), rng)
    x0 = best[0].copy()
    simplex = np.vstack([x0, x0 + 0.005 * (upper - lower) * np.eye(dimension)])
    try:
        _scipy_minimize(g, x0, method="Nelder-Mead", options={"maxfev": budget, "initial_simplex": simplex,
                                                             "xatol": 1e-14, "fatol": 1e-16, "adaptive": True})
    except _Spent:
        pass
    return best[0].tolist()
