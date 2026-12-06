"""Black-box minimisation: find a low value of a hidden function of several real variables within a limited number of
evaluations.

The function is a shifted and rotated test function of a known kind (FUNCTIONS: the ill-conditioned ellipsoid, the
discus and Rosenbrock's function of the BBOB suite), its minimiser drawn uniformly from [-4, 4]^d inside the box
[-5, 5]^d and its minimum value 0. The harness builds it from the instance's hidden parameters (`prepare`) and gives
the program a callable that counts its calls and raises once the budget is spent; the host evaluates the returned
point with the same code. The value of an answer is f at the point over f at the centre of the box (the trivial
answer), so the trivial value is 1, the reference value is the minimum 0, and the gap is absolute.
"""

from __future__ import annotations

import numpy as np

from evotaste.open_tasks.core import Argument, Family, float_list

LOWER, UPPER = -5.0, 5.0

# Executed in the sandbox (inside the harness, before the program is imported) and on the host: `make(hidden)` returns
# the budgeted callable given to the program and the bare function used for scoring.
FUNCTIONS = r'''
import numpy as _np


def make(h):
    d, kind = h["dimension"], h["kind"]
    shift, rotation = _np.asarray(h["shift"], float), _np.asarray(h["rotation"], float)
    if kind == "ellipsoid":
        c = 10.0 ** (6 * _np.arange(d) / (d - 1))

        def raw(x):
            z = rotation @ (x - shift)
            return float(c @ (z * z))
    elif kind == "rosenbrock":
        def raw(x):
            z = rotation @ (x - shift) + 1.0
            return float(_np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2 + (z[:-1] - 1.0) ** 2))
    elif kind == "discus":
        def raw(x):
            z = rotation @ (x - shift)
            return float(1e6 * z[0] ** 2 + _np.sum(z[1:] ** 2))
    else:
        raise ValueError(f"unknown function {kind!r}")
    budget, calls = h["budget"], [0]

    def f(x):
        if calls[0] >= budget:
            raise RuntimeError("the evaluation budget is spent")
        calls[0] += 1
        x = _np.asarray(x, float)
        if x.shape != (d,):
            raise ValueError(f"f takes a list of {d} numbers")
        return raw(x)

    return f, raw
'''
PREPARE = FUNCTIONS + "\nargs.insert(0, make(hidden[\"function\"])[0])\n"


def _raw(hidden: dict):
    scope: dict = {}
    exec(FUNCTIONS, scope)
    return scope["make"](hidden)[1]


def value(instance: dict, answer) -> float:
    h = instance["function"]
    x = float_list(answer, "the answer", h["dimension"], LOWER, UPPER)
    return _raw(h)(np.asarray(x)) / instance["scale"]


def generate(p: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    d = p["dimension"]
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    rotation = q * np.sign(np.diag(r))  # a uniformly random orthogonal matrix
    h = {"kind": p["kind"], "dimension": d, "budget": p["budget"], "shift": rng.uniform(-4, 4, d).tolist(),
         "rotation": rotation.tolist()}
    scale = _raw(h)(np.zeros(d))
    return {"dimension": d, "lower": LOWER, "upper": UPPER, "budget": p["budget"], "function": h, "scale": scale}


FORMULAS = {
    "ellipsoid": "f(x) = sum over i = 1..d of 10^(6 (i - 1) / (d - 1)) z_i^2",
    "rosenbrock": "f(x) = sum over i = 1..d - 1 of 100 (w_(i+1) - w_i^2)^2 + (w_i - 1)^2 with w = z + 1",
    "discus": "f(x) = 10^6 z_1^2 + z_2^2 + ... + z_d^2",
}


def describe(p: dict) -> str:
    return (f"In each, d = {p['dimension']}, the bounds are {LOWER:g} and {UPPER:g}, the budget is {p['budget']} "
            f"calls, and {FORMULAS[p['kind']]}, where z = Q (x - c) for a rotation Q (a random orthogonal matrix) and "
            f"a point c drawn uniformly from [-4, 4]^d, both unknown to your function; the least value of f is 0, at "
            f"x = c.")


def reference(instance: dict, seed: int) -> float:
    return 0.0


# Left out: the sharp ridge (the (1+1)-ES stalls there at 2 to 3 decades, below the standard band), the bent cigar
# and power functions (the simplest searches reach 7 decades or more, as deep as CMA-ES), the discus in 5 dimensions
# (the (1+1)-ES is too good), Rosenbrock below 6 and above 8 dimensions (a second local minimum traps the strong
# program on some instances). Budgets are large enough for CMA-ES to converge: doubling one deepens the (1+1)-ES's
# result by a fraction of a decade only.
SETTINGS = {
    "ellipsoid-d5-b2000": {"kind": "ellipsoid", "dimension": 5, "budget": 2000},
    "ellipsoid-d8-b6000": {"kind": "ellipsoid", "dimension": 8, "budget": 6000},
    "ellipsoid-d10-b10000": {"kind": "ellipsoid", "dimension": 10, "budget": 10000},
    "ellipsoid-d12-b15000": {"kind": "ellipsoid", "dimension": 12, "budget": 15000},
    "ellipsoid-d15-b20000": {"kind": "ellipsoid", "dimension": 15, "budget": 20000},
    "rosenbrock-d8-b6000": {"kind": "rosenbrock", "dimension": 8, "budget": 6000},
    "discus-d6-b5000": {"kind": "discus", "dimension": 6, "budget": 5000},
    "discus-d8-b8000": {"kind": "discus", "dimension": 8, "budget": 8000},
}

FAMILY = Family(
    name="blackbox", module="blackbox", function="minimize",
    arguments=(Argument("f", "Callable[[list[float]], float]", "the function to minimise: `f(x)` takes a list (or "
                                                               "NumPy array) of `dimension` numbers and returns a "
                                                               "float"),
               Argument("dimension", "int", "the number of variables"),
               Argument("lower", "float", "the least value allowed for every variable"),
               Argument("upper", "float", "the greatest value allowed for every variable"),
               Argument("budget", "int", "how many times `f` may be called; every further call raises an error")),
    returns="list[float]",
    task="The function looks for a point at which the function `f` is low. The lower `f` is at the point returned, the "
         "better.",
    answer="a point: a list of `dimension` numbers. It need not be a point at which `f` was called.",
    validity=("the answer is a list of `dimension` finite numbers, each between `lower` and `upper`.",),
    better="for a lower value of f at the point returned",
    example="`minimize(f, 2, -5.0, 5.0, 100, 0)`, where f(x) is (x[0] - 1)^2 + (x[1] + 2)^2, could return `[0.9, "
            "-2.1]`, where f is 0.02.",
    sense="min", relative=False, epsilon=2e-7, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, prepare=PREPARE, hidden=("function",), provided=("f",),
    called=lambda instance, y: y / instance["scale"])
