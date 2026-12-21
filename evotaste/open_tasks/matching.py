"""Euclidean matching: pair up points in the plane so that the pairs are together as short as possible.

Instances are an even number of integer points in a 1000 x 1000 square, uniform or in clusters; distances are
Euclidean, rounded to the nearest integer as in TSPLIB (core.distance). The optimum is computable in polynomial time,
but not by any short program; the reference value is the strong program's on the host with REFERENCE_EFFORT times its
search (its rounds extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, clustered_point, distance, host_call, int_list, list_of

REFERENCE_EFFORT = 8
SIDE = 1000


def value(instance: dict, answer) -> float:
    points = instance["points"]
    n = len(points)
    pairs = [int_list(pair, f"the answer[{k}]", 2, 0, n - 1)
             for k, pair in enumerate(list_of(answer, "the answer", n // 2))]
    seen = [i for pair in pairs for i in pair]
    if len(set(seen)) != n:
        twice = next(i for i in seen if seen.count(i) > 1)
        raise Invalid(f"point {twice} is in more than one pair (or paired with itself)")
    return float(sum(distance(points[a], points[b]) for a, b in pairs))


def canonical(answer: list) -> list:
    """The pairs in any order, each either way round, are one matching: each pair ascending, the pairs sorted."""
    return sorted(sorted(pair) for pair in answer)


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    if p["clusters"]:
        centres = [(rng.uniform(0, SIDE), rng.uniform(0, SIDE)) for _ in range(p["clusters"])]
        points = [clustered_point(centres, p["spread"], SIDE + 1, rng) for _ in range(p["n"])]
    else:
        points = [[rng.randint(0, SIDE), rng.randint(0, SIDE)] for _ in range(p["n"])]
    return {"points": points}


def describe(p: dict) -> str:
    where = ("drawn uniformly" if not p["clusters"] else
             f"normally distributed with standard deviation {p['spread']} around {p['clusters']} centres drawn "
             f"uniformly (rounded, and moved onto the square if outside)")
    return f"Each has {p['n']} points with integer coordinates from 0 to 1000, {where}."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "n100-uniform": {"n": 100, "clusters": 0},
    "n200-uniform": {"n": 200, "clusters": 0},
    "n200-clustered": {"n": 200, "clusters": 5, "spread": 60},
    "n300-uniform": {"n": 300, "clusters": 0},
    "n300-clustered": {"n": 300, "clusters": 8, "spread": 50},
    "n400-uniform": {"n": 400, "clusters": 0},
    "n500-clustered": {"n": 500, "clusters": 10, "spread": 60},
    "n600-uniform": {"n": 600, "clusters": 0},
}

FAMILY = Family(
    name="euclidean-matching", module="matching", function="pair",
    arguments=(Argument("points", "list[list[int]]", "the points [x, y]; there is an even number of them"),),
    returns="list[list[int]]",
    task="The function splits the points into pairs, every point in one pair only. The length of a pair of points "
         "p and q is the Euclidean distance rounded to the nearest integer, int(sqrt((px - qx)^2 + (py - qy)^2) + "
         "0.5). The smaller the total length of the pairs, the better.",
    answer="a list `pairs` of len(points) / 2 pairs, in any order: each pair is [i, j], the indices of its two points.",
    validity=("`pairs` is a list of len(points) / 2 lists of two integers, each between 0 and len(points) - 1;",
              "every index appears in one pair only, so no point is paired with itself or left out."),
    better="for a smaller total length",
    example="`pair([[0, 0], [10, 0], [0, 1], [10, 1]], 0)` could return `[[0, 2], [1, 3]]`, two pairs of length 1, "
            "2 in all; `[[0, 1], [2, 3]]` would be 20 long.",
    sense="min", relative=True, epsilon=0.02, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
