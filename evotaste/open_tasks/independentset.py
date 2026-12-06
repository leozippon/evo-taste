"""Maximum-weight independent set: choose vertices of given weights, no two adjacent, of the greatest total weight.

Instances are random graphs, Erdos-Renyi or geometric (points in the unit square joined within a radius, which gives
dense neighbourhoods and many triangles), with integer vertex weights drawn uniformly and vertex numbers in random
order. No optimum is known; the reference value is the strong program's on the host with REFERENCE_EFFORT times its
search (its rounds extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import math
import random

from evotaste.open_tasks.core import Argument, Family, Invalid, chosen, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    weights = instance["weights"]
    chosen = index_set(answer, "the answer", instance["n"])
    inside = set(chosen)
    for u, v in instance["edges"]:
        if u in inside and v in inside:
            raise Invalid(f"vertices {u} and {v} are both chosen and joined by an edge")
    return float(sum(weights[v] for v in chosen))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, k = p["n"], p["degree"]
    if p["graph"] == "gnp":
        q = k / (n - 1)
        pairs = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < q]
    elif p["graph"] == "geometric":
        r2 = k / (math.pi * (n - 1))
        pts = [(rng.random(), rng.random()) for _ in range(n)]
        pairs = [(u, v) for u in range(n) for v in range(u + 1, n)
                 if (pts[u][0] - pts[v][0]) ** 2 + (pts[u][1] - pts[v][1]) ** 2 < r2]
    else:
        raise ValueError(f"unknown graph {p['graph']!r}")
    label = list(range(n))
    rng.shuffle(label)
    edges = [sorted((label[u], label[v])) for u, v in pairs]
    rng.shuffle(edges)
    return {"n": n, "edges": edges, "weights": [rng.randint(1, p["weight"]) for _ in range(n)]}


def describe(p: dict) -> str:
    n, k = p["n"], p["degree"]
    if p["graph"] == "gnp":
        graph = (f"Each is a random graph with {n} vertices in which every pair of vertices is joined independently "
                 f"with probability {k / (n - 1):.4g} (about {k:g} edges per vertex)")
    else:
        graph = (f"Each is a random geometric graph: {n} points drawn uniformly in the unit square, two of them joined "
                 f"when they are closer than {math.sqrt(k / (math.pi * (n - 1))):.4g} (about {k:g} edges per "
                 f"vertex)")
    return (f"{graph}; every vertex has an integer weight drawn uniformly from 1 to {p['weight']}, and the vertices "
            f"are numbered in random order.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def draw(rng: random.Random) -> dict:
    """A setting for the generated training stream: around the fixed settings and wider. It may be one of the fixed
    settings: problems.draw_setting draws again then."""
    graph = rng.choice(["gnp", "geometric"])
    p = {"graph": graph, "n": rng.randint(300, 800),
         "degree": rng.randint(5, 12) if graph == "gnp" else rng.randint(10, 18), "weight": rng.choice([10, 100])}
    return p


# 300 vertices and more: on graphs of 150 to 260 vertices the greedy rule's score varies from 0.48 to 0.77 between
# draws of two instances. Geometric graphs with fewer than 10 edges per vertex are left out (the greedy rule scores 0.77
# to 0.82 there), random graphs with more than 12 too (the strong program's kicks cost more and its eightfold run often
# finds better, down to 0.79).
SETTINGS = {
    "gnp-n300-d8": {"graph": "gnp", "n": 300, "degree": 8, "weight": 100},
    "gnp-n400-d12-w10": {"graph": "gnp", "n": 400, "degree": 12, "weight": 10},
    "gnp-n600-d6": {"graph": "gnp", "n": 600, "degree": 6, "weight": 100},
    "gnp-n800-d10": {"graph": "gnp", "n": 800, "degree": 10, "weight": 100},
    "geo-n300-d12": {"graph": "geometric", "n": 300, "degree": 12, "weight": 100},
    "geo-n500-d14-w10": {"graph": "geometric", "n": 500, "degree": 14, "weight": 10},
    "geo-n700-d16": {"graph": "geometric", "n": 700, "degree": 16, "weight": 100},
    "geo-n800-d10-w10": {"graph": "geometric", "n": 800, "degree": 10, "weight": 10},
}

FAMILY = Family(
    name="independent-set", module="independentset", function="select",
    arguments=(Argument("n", "int", "the number of vertices, numbered 0 to n - 1"),
               Argument("edges", "list[list[int]]", "the edges, each as [u, v] with u < v; no pair appears twice"),
               Argument("weights", "list[int]", "the weight of each vertex, a positive integer")),
    returns="list[int]",
    task="The function chooses vertices of a graph, no two of which are joined by an edge. The larger the total "
         "weight of the chosen vertices, the better.",
    answer="the list of the chosen vertices, in any order.",
    validity=("the answer is a list of distinct integers, each between 0 and n - 1;",
              "no edge joins two chosen vertices."),
    better="for a larger total weight",
    example="`select(4, [[0, 1], [1, 2], [2, 3], [0, 3]], [5, 2, 4, 3], 0)` could return `[1, 3]`: vertices 1 and 3 "
            "are not joined, and their total weight is 2 + 3 = 5.",
    sense="max", relative=True, epsilon=0.0125, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=chosen)
