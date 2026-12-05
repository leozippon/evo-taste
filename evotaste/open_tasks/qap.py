"""Quadratic assignment: assign facilities to locations, one each, so that the sum of flow times distance over all
pairs of facilities is least.

Instances in the manner of QAPLIB's generated sets: flows and distances uniform at random (Taillard's `a` sets), or
locations on a grid with Manhattan distances and sparse small flows (as Nugent's). Both matrices are symmetric with a
zero diagonal, and facilities are numbered in random order. No optimum is known; the reference value is the strong
program's on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never
worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    flow, distance = instance["flow"], instance["distance"]
    n = len(flow)
    location = index_set(answer, "the answer", n, n)
    return float(sum(flow[i][j] * distance[location[i]][location[j]] for i in range(n) for j in range(n)))


def _symmetric(n: int, entry) -> list[list[int]]:
    m = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            m[i][j] = m[j][i] = entry()
    return m


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, kind = p["n"], p["kind"]
    if kind == "uniform":
        flow = _symmetric(n, lambda: rng.randint(0, 99))
        distance = _symmetric(n, lambda: rng.randint(0, 99))
    elif kind == "grid":
        rows, cols = p["rows"], p["cols"]
        if rows * cols != n:
            raise ValueError(f"a {rows} x {cols} grid has no {n} cells")
        cells = [(r, c) for r in range(rows) for c in range(cols)]
        distance = [[abs(r - s) + abs(c - t) for s, t in cells] for r, c in cells]
        flow = _symmetric(n, lambda: rng.randint(1, 10) if rng.random() < p["density"] else 0)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    order = list(range(n))
    rng.shuffle(order)  # facilities in random order
    flow = [[flow[i][j] for j in order] for i in order]
    return {"flow": flow, "distance": distance}


def describe(p: dict) -> str:
    n, kind = p["n"], p["kind"]
    if kind == "uniform":
        return (f"Each has {n} facilities and {n} locations; every flow and every distance between two distinct "
                f"facilities or locations is an integer drawn uniformly from 0 to 99 (both matrices symmetric).")
    return (f"Each has {n} facilities and {n} locations, the cells of a {p['rows']} x {p['cols']} grid with the "
            f"Manhattan distance between cells; the flow between two facilities is 0 with probability "
            f"{1 - p['density']:g} and otherwise an integer drawn uniformly from 1 to 10 (symmetric), and the "
            f"facilities are numbered in random order.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def draw(rng: random.Random) -> dict:
    """A setting for the generated training stream: around the fixed settings and wider (never one of them)."""
    while True:
        if rng.random() < 0.5:
            p = {"n": rng.randint(22, 42), "kind": "uniform"}
        else:
            rows = rng.randint(4, 6)
            cols = rng.randint(rows, 8)
            p = {"n": rows * cols, "kind": "grid", "rows": rows, "cols": cols,
                 "density": round(rng.uniform(0.25, 0.55), 2)}
        if p not in SETTINGS.values():
            return p


# Grids with flows between at most 55% of the pairs: denser, the pairwise exchange scores up to 0.8. Uniform matrices
# up to 40 facilities: at 50 the strong program's tabu search is 0.2 to 0.8% above its eightfold run
# (0.87 to 0.98 per instance). Clustered locations with sparse heavy-tailed flows (Taillard's `b` sets) are left out:
# runs of the same search differ by up to 7% there, so the reference is erratic (the strong program scores 0.75 to 1
# per instance) and the pairwise exchange 0.59 to 0.95.
SETTINGS = {
    "uniform-n20": {"n": 20, "kind": "uniform"},
    "uniform-n28": {"n": 28, "kind": "uniform"},
    "uniform-n35": {"n": 35, "kind": "uniform"},
    "uniform-n40": {"n": 40, "kind": "uniform"},
    "grid-4x6-d50": {"n": 24, "kind": "grid", "rows": 4, "cols": 6, "density": 0.5},
    "grid-5x6-d50": {"n": 30, "kind": "grid", "rows": 5, "cols": 6, "density": 0.5},
    "grid-6x6-d40": {"n": 36, "kind": "grid", "rows": 6, "cols": 6, "density": 0.4},
    "grid-6x8-d30": {"n": 48, "kind": "grid", "rows": 6, "cols": 8, "density": 0.3},
}

FAMILY = Family(
    name="quadratic-assignment", module="qap", function="locate",
    arguments=(Argument("flow", "list[list[int]]", "`flow[i][j]` is the flow between facilities i and j, a "
                                                   "non-negative integer; symmetric, with zeros on the diagonal"),
               Argument("distance", "list[list[int]]", "`distance[k][l]` is the distance between locations k and l, "
                                                       "a non-negative integer; symmetric, with zeros on the "
                                                       "diagonal; there are as many locations as facilities")),
    returns="list[int]",
    task="The function puts every facility at its own location. The cost is the sum, over all ordered pairs of "
         "facilities i and j, of `flow[i][j]` times the distance between the locations of i and j; the smaller it "
         "is, the better.",
    answer="a list `location` with one entry per facility: `location[i]` is the location of facility i.",
    validity=("the answer is a list of len(flow) distinct integers, each between 0 and len(flow) - 1, so that every "
              "location holds one facility.",),
    better="for a smaller cost",
    example="`locate([[0, 3, 1], [3, 0, 2], [1, 2, 0]], [[0, 5, 2], [5, 0, 4], [2, 4, 0]], 0)` could return "
            "`[1, 2, 0]`: facilities 0, 1 and 2 are at locations 1, 2 and 0, so the pairs {0, 1}, {0, 2} and {1, 2} "
            "cost 3 x 4, 1 x 5 and 2 x 2, and the cost, counting each pair in both orders, is 2 x (12 + 5 + 4) = 42.",
    sense="min", relative=True, epsilon=0.02, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
