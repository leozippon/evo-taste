"""The mechanical comparison of two programs for open tasks: the method census's construct profile
(evotaste.analysis.method.construct_profile) plus four constructs that tell heuristics apart: random numbers, NumPy,
SciPy, and an exponential (as in an annealing acceptance rule). The distance of two programs is the Jaccard distance of
their profiles; the modal attempt of a set is its medoid under that distance.
"""

from __future__ import annotations

import ast

from evotaste.analysis.method import construct_profile, jaccard

RANDOM_CALLS = frozenset({"random", "randint", "randrange", "uniform", "choice", "choices", "sample", "shuffle",
                          "default_rng", "standard_normal", "normal", "gauss", "integers", "permutation", "rand",
                          "randn"})


def profile(program: str | None) -> frozenset[str] | None:
    """The construct profile of a program, None when it does not parse."""
    base = construct_profile(program)
    if base is None:
        return None
    found = set(base)
    for n in ast.walk(ast.parse(program)):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            roots = {(a.name if isinstance(n, ast.Import) else n.module or "").split(".")[0] for a in n.names}
            found |= {r for r in roots if r in ("random", "numpy", "scipy")}
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name in RANDOM_CALLS:
                found.add("random")
            if name == "exp":
                found.add("exp")
    return frozenset(found)


def distance(a: frozenset, b: frozenset) -> float:
    return jaccard(a, b)


def medoid(profiles: dict[int, frozenset]) -> int:
    """The key whose profile is nearest on average to the others' (ties to the lowest key)."""
    keys = sorted(profiles)
    return min(keys, key=lambda k: (sum(distance(profiles[k], profiles[j]) for j in keys), k))
