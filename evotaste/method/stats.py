"""Statistics of the method reports: the bootstrap over problems within families, and the measures of how much of a
feature's variation lies between lineages."""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import rankdata

SEED = 20261129
PERMUTATIONS = 1000  # of lineage labels within problems, for the intraclass correlation's p


def item_draws(groups, b: int, rng) -> np.ndarray:
    """b x N resampling counts, items drawn with replacement within each group, so every draw keeps the composition
    of the problem set."""
    groups = np.asarray(groups)
    w = np.zeros((b, len(groups)))
    for g in dict.fromkeys(groups):
        idx = np.flatnonzero(groups == g)
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=b)
    return w


def ci(draws) -> tuple[float, float]:
    """95% percentile interval of the finite draws."""
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    if not len(draws):
        return math.nan, math.nan
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


class Boot:
    """Row 0: the estimate (every item once); rows 1..b: item bootstrap draws within the given groups."""

    def __init__(self, groups, b: int, seed: int = SEED):
        self.w = np.vstack([np.ones(len(groups)), item_draws(groups, b, np.random.default_rng(seed))])

    def ratio(self, num, den) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.w @ np.asarray(num, float)) / (self.w @ np.asarray(den, float))


def fig(draws: np.ndarray, n: int | None = None) -> dict:
    """A figure of a report: the estimate, its interval and, if given, the count it rests on."""
    out = {"value": None if not np.isfinite(draws[0]) else round(float(draws[0]), 4),
           "ci": [None if not np.isfinite(x) else round(x, 4) for x in ci(draws[1:])]}
    return out if n is None else out | {"n": int(n)}


def kappa(a, b) -> float:
    """Cohen's kappa of two label sequences."""
    a, b = np.asarray(a), np.asarray(b)
    if not len(a):
        return math.nan
    cats = sorted(set(a) | set(b))
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return (po - pe) / (1 - pe) if pe < 1 else math.nan


def icc(y: np.ndarray, group: np.ndarray, problem: np.ndarray) -> tuple[float, float]:
    """The problems' share of the variance of y (eta squared), and the intraclass correlation of the groups (one-way,
    unbalanced) on y centred by problem: the share of the variance left within problems that lies between groups."""
    y = np.asarray(y, float)
    p = np.unique(problem, return_inverse=True)[1]
    cnt = np.bincount(p)
    mean_p = np.bincount(p, y) / cnt
    total = float(((y - y.mean()) ** 2).sum())
    eta2 = float((cnt * (mean_p - y.mean()) ** 2).sum()) / total if total > 0 else float("nan")
    return eta2, _icc(y - mean_p[p], np.unique(group, return_inverse=True)[1])


def _icc(c: np.ndarray, g: np.ndarray) -> float:
    n_g, n = np.bincount(g), len(c)
    k = int((n_g > 0).sum())
    if k < 2 or n <= k:
        return float("nan")
    s_g = np.bincount(g, c)
    between = float((s_g[n_g > 0] ** 2 / n_g[n_g > 0]).sum())
    msb, msw = (between - c.sum() ** 2 / n) / (k - 1), (float((c * c).sum()) - between) / (n - k)
    k0 = (n - float((n_g ** 2).sum()) / n) / (k - 1)
    denom = msb + (k0 - 1) * msw
    return float((msb - msw) / denom) if denom > 0 else float("nan")


def icc_permutation_p(y: np.ndarray, group: np.ndarray, problem: np.ndarray, n: int = PERMUTATIONS,
                      seed: int = SEED) -> float:
    """One-sided p of the groups' intraclass correlation against groups shuffled among the attempts of each problem."""
    y = np.asarray(y, float)
    p = np.unique(problem, return_inverse=True)[1]
    g = np.unique(group, return_inverse=True)[1]
    c = y - (np.bincount(p, y) / np.bincount(p))[p]
    observed = _icc(c, g)
    if np.isnan(observed):
        return float("nan")
    rng, order, hits = np.random.default_rng(seed), np.argsort(p, kind="stable"), 0
    shuffled = np.empty_like(g)
    for _ in range(n):
        shuffled[order] = g[np.lexsort((rng.random(len(p)), p))]
        hits += _icc(c, shuffled) >= observed - 1e-12
    return (1 + hits) / (1 + n)


def between_lineages(lineage, problem, y) -> dict | None:
    """How much of a feature's variation lies between lineages, from one value per attempt: the attempts, the
    feature's share among them, the problems' share of its variance, the lineages' intraclass correlation on values
    centred by problem and its p against lineage labels shuffled within problems. None with fewer than two lineages
    or a feature that does not vary."""
    lineage, problem, y = np.asarray(lineage), np.asarray(problem), np.asarray(y, float)
    if len(set(lineage.tolist())) < 2 or len(set(y.tolist())) < 2:
        return None
    eta2, rho = icc(y, lineage, problem)
    return {"attempts": len(y), "share": round(float(y.mean()), 4), "problems_eta2": round(eta2, 4),
            "lineages_icc": round(rho, 4), "icc_permutation_p": round(icc_permutation_p(y, lineage, problem), 4)}


def rank_correlation(x, y, seed: int = SEED) -> tuple[float, float]:
    """Spearman's rho of x and y and its one-sided permutation p: how often a permutation of y correlates at least as
    highly with x. One-sided because every hypothesis it is used for says "above zero" (selection scores go with blind
    scores, a lineage's method on one role with its method on another)."""
    return _permuted(rankdata(x), rankdata(y), seed, two_sided=False)


def partial_rank_correlation(x, y, z, seed: int = SEED) -> tuple[float, float]:
    """Spearman's partial rho of x and y given z: the correlation of what a linear fit on the ranks of z leaves of the
    ranks of x and of the ranks of y, and its two-sided permutation p (those residuals permuted). It says whether x
    goes with y, in either direction, beyond what z already accounts for."""
    rz = rankdata(z)
    rz = rz - rz.mean()

    def left(r):
        r = r - r.mean()
        return r - (r @ rz / (rz @ rz)) * rz if rz @ rz > 0 else r
    return _permuted(left(rankdata(x)), left(rankdata(y)), seed, two_sided=True)


def _permuted(a: np.ndarray, b: np.ndarray, seed: int, two_sided: bool) -> tuple[float, float]:
    """The correlation of a and b and its p under permutations of b: every permutation up to 8 points (the observed
    order among them), else 100,000 drawn ones with the observed order counted in, so that p is never 0. NaN when
    either does not vary."""
    a, b = a - a.mean(), b - b.mean()
    if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
        return float("nan"), float("nan")
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    rho = float(a @ b / scale)
    exact = len(b) <= 8
    if exact:
        perms = np.array(list(itertools.permutations(b)))
    else:
        rng = np.random.default_rng(seed)
        perms = np.array([rng.permutation(b) for _ in range(100_000)])
    drawn = perms @ a / scale
    hits = int(np.sum((np.abs(drawn) >= abs(rho) - 1e-12) if two_sided else (drawn >= rho - 1e-12)))
    return rho, hits / len(perms) if exact else (1 + hits) / (1 + len(perms))
