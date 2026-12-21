"""Communication tree: join points by a tree so that the traffic between every two points, carried along the tree's
path between them, costs as little as possible in all. A pair's traffic is the product of the points' weights.

The optimum communication spanning tree of Hu's, with the product requirements of Rothlauf's and Fischer's instances:
integer points in a 1000 x 1000 square, uniform or in wide clusters, with integer weights; any two points may be
joined, at the distance between them rounded as in TSPLIB (core.distance). The cost is the sum over the tree's lines of
the line's length times the weight on one side times the weight on the other. In tight clusters the best star is far
off, which leaves the standard program out of its band; those were left out. No optimum is known; the reference value
is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run,
so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, clustered_point, distance, host_call, int_list

REFERENCE_EFFORT = 8
SIDE = 1000


def value(instance: dict, answer) -> float:
    points, weights = instance["points"], instance["weights"]
    n = len(points)
    parent = int_list(answer, "parent", n, -1, n - 1)
    if parent[0] != -1:
        raise Invalid(f"parent[0] is {parent[0]}, not -1")
    depth = [0] + [-1] * (n - 1)  # the number of lines from a point to point 0, once known
    for v in range(1, n):
        path = []
        while depth[v] < 0:
            if parent[v] == -1:
                raise Invalid(f"parent[{v}] is -1: only point 0 has no parent")
            path.append(v)
            v = parent[v]
            if len(path) > n:
                raise Invalid(f"following parent from point {path[0]} goes round in a circle")
        for d, u in enumerate(reversed(path), depth[v] + 1):
            depth[u] = d
    below = list(weights)  # the weight of each point's subtree
    total = sum(weights)
    cost = 0
    for v in sorted(range(1, n), key=depth.__getitem__, reverse=True):
        cost += distance(points[v], points[parent[v]]) * below[v] * (total - below[v])
        below[parent[v]] += below[v]
    return float(cost)


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    if p["clusters"]:
        centres = [(rng.uniform(0, SIDE), rng.uniform(0, SIDE)) for _ in range(p["clusters"])]
        points = [clustered_point(centres, p["spread"], SIDE + 1, rng) for _ in range(p["n"])]
    else:
        points = [[rng.randint(0, SIDE), rng.randint(0, SIDE)] for _ in range(p["n"])]
    return {"points": points, "weights": [rng.randint(1, p["weight"]) for _ in range(p["n"])]}


def describe(p: dict) -> str:
    where = ("drawn uniformly" if not p["clusters"] else
             f"normally distributed with standard deviation {p['spread']} around {p['clusters']} centres drawn "
             f"uniformly (rounded, and moved onto the square if outside)")
    return (f"Each has {p['n']} points with integer coordinates from 0 to 1000, {where}, and weights drawn uniformly "
            f"from the integers 1 to {p['weight']}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "n60-uniform-w10": {"n": 60, "clusters": 0, "weight": 10},
    "n80-uniform-w1000": {"n": 80, "clusters": 0, "weight": 1000},
    "n100-uniform-w100": {"n": 100, "clusters": 0, "weight": 100},
    "n120-uniform-w1000": {"n": 120, "clusters": 0, "weight": 1000},
    "n150-uniform-w10": {"n": 150, "clusters": 0, "weight": 10},
    "n180-clustered-w100": {"n": 180, "clusters": 4, "spread": 150, "weight": 100},
    "n200-uniform-w1000": {"n": 200, "clusters": 0, "weight": 1000},
    "n250-uniform-w100": {"n": 250, "clusters": 0, "weight": 100},
}

FAMILY = Family(
    name="communication-tree", module="communication", function="span",
    arguments=(Argument("points", "list[list[int]]", "the points [x, y]"),
               Argument("weights", "list[int]", "`weights[i]` is the weight of point i")),
    returns="list[int]",
    task="The function joins the points by a tree: n - 1 lines, each between two points, such that every point can "
         "be reached from every other along the lines. A line between points u and v is the Euclidean distance "
         "between them rounded to the nearest integer long. Between every two points u and v, a traffic of "
         "weights[u] * weights[v] travels along the tree's path between them, and costs its amount times the path's "
         "length. The smaller the total cost of all the traffic, the better.",
    answer="the tree as a list `parent` with one entry per point, in the order of `points`: `parent[0]` is -1, and "
           "for every other point i, `parent[i]` is the point that i is joined to on its path towards point 0.",
    validity=("`parent` is a list of len(points) integers, `parent[0]` is -1 and every other entry is between 0 and "
              "len(points) - 1;",
              "following `parent` from any point leads to point 0 (it never goes round in a circle)."),
    better="for a smaller total cost",
    example="`span([[0, 0], [3, 4], [6, 0]], [1, 2, 1], 0)` could return `[-1, 0, 1]`: lines 0-1 (length 5) and 1-2 "
            "(length 5). Traffic 0-1 is 2, 1-2 is 2 and 0-2 is 1 along a path of length 10, so the cost is "
            "2 * 5 + 2 * 5 + 1 * 10 = 30. `[-1, 2, 0]` (lines 0-2 and 2-1) would cost 1 * 6 + 2 * 5 + 2 * 11 = 38; "
            "`[-1, 2, 1]` would go round in a circle between points 1 and 2.",
    sense="min", relative=True, epsilon=0.015, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
