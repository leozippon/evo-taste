"""Euclidean travelling salesman: the shortest closed tour through given points in the plane.

Instances are points with integer coordinates in a 10,000 square, uniform or grouped around random centres, as in the
DIMACS challenge's uniform and clustered sets. No optimum is known; the reference value is the strong program's on the
host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the
strong program itself).
"""

from __future__ import annotations

import math
import random

from evotaste.open_tasks.core import Argument, Family, clustered_point, host_call, index_set

REFERENCE_EFFORT = 8
SIDE = 10000


def value(instance: dict, answer) -> float:
    points = instance["points"]
    order = index_set(answer, "the answer", len(points), len(points))
    return sum(math.dist(points[a], points[b]) for a, b in zip(order, order[1:] + order[:1]))


def canonical(answer: list) -> list:
    """A tour up to where it starts and which way round it goes (the empty tour, which a program holds before it has
    placed a city, is its own form)."""
    if not answer:
        return answer
    k = answer.index(min(answer))
    tour = answer[k:] + answer[:k]
    return tour if len(tour) < 3 or tour[1] < tour[-1] else [tour[0], *reversed(tour[1:])]


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n = p["n"]
    if p["kind"] == "uniform":
        points = [[rng.randrange(SIDE), rng.randrange(SIDE)] for _ in range(n)]
    elif p["kind"] == "clustered":
        centres = [(rng.uniform(0, SIDE), rng.uniform(0, SIDE)) for _ in range(p["clusters"])]
        points = [clustered_point(centres, p["spread"], SIDE, rng) for _ in range(n)]
    else:
        raise ValueError(f"unknown kind {p['kind']!r}")
    rng.shuffle(points)
    return {"points": points}


def describe(p: dict) -> str:
    n = p["n"]
    if p["kind"] == "uniform":
        where = "drawn uniformly from 0 to 9999"
    else:
        where = (f"drawn around {p['clusters']} centres placed uniformly at random in the square (each point from a "
                 f"normal distribution with standard deviation {p['spread']} around a random one of them, rounded and "
                 f"clipped to 0..9999)")
    return f"Each has {n} points whose integer coordinates are {where}, in random order."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


# At least 150 points: with 100 the trivial tour is only about six times the reference and the nearest-neighbour tour
# scores about 0.62. At most 12 clusters of spread 500 or more: with 20 tight clusters (spread 300) the order of the
# clusters decides the tour, and the strong program stays up to 3% above its own longer run.
SETTINGS = {
    "uniform-n150": {"n": 150, "kind": "uniform"},
    "uniform-n250": {"n": 250, "kind": "uniform"},
    "uniform-n400": {"n": 400, "kind": "uniform"},
    "uniform-n600": {"n": 600, "kind": "uniform"},
    "clustered-n200-c10": {"n": 200, "kind": "clustered", "clusters": 10, "spread": 500},
    "clustered-n300-c6": {"n": 300, "kind": "clustered", "clusters": 6, "spread": 800},
    "clustered-n400-c12": {"n": 400, "kind": "clustered", "clusters": 12, "spread": 500},
    "clustered-n500-c8": {"n": 500, "kind": "clustered", "clusters": 8, "spread": 600},
}


def draw(rng: random.Random) -> dict:
    """A setting from the family's ranges (sizes around the fixed settings' and wider). It may be one of the fixed
    settings: problems.draw_setting draws again then."""
    n = rng.randrange(150, 651, 10)
    if rng.random() < 0.5:
        p = {"n": n, "kind": "uniform"}
    else:
        p = {"n": n, "kind": "clustered", "clusters": rng.randint(4, 12), "spread": rng.choice([500, 600, 800])}
    return p


FAMILY = Family(
    name="tsp", module="tsp", function="tour",
    arguments=(Argument("points", "list[list[int]]", "the points, each as [x, y] with integer coordinates"),),
    returns="list[int]",
    task="The function finds a closed tour that visits every point once and returns to the first. Its length is the "
         "sum of the Euclidean distances between consecutive points of the tour, the last back to the first; the "
         "shorter, the better.",
    answer="the order of the tour: a list of the point indices 0 to len(points) - 1, each once.",
    validity=("the answer is a list of len(points) distinct integers, each between 0 and len(points) - 1.",),
    better="for a shorter tour",
    example="`tour([[0, 0], [3, 0], [3, 4], [0, 4], [1, 2]], 0)` could return `[0, 1, 4, 2, 3]`: the tour goes "
            "(0, 0), (3, 0), (1, 2), (3, 4), (0, 4) and back to (0, 0), of length 3 + about 2.828 + about 2.828 + 3 "
            "+ 4, about 15.66.",
    sense="min", relative=True, epsilon=0.012, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
