"""Maximum cut: split the vertices of a weighted graph into two sides so that the edges between the sides weigh the
most.

Instances are random graphs, Erdos-Renyi or geometric (points in the unit square joined within a radius, which gives
many triangles), with unit or random integer weights, and vertex numbers in random order. No optimum is known; the
reference value is the strong program's on the host with REFERENCE_EFFORT times its search.
"""

from __future__ import annotations

import math
import random

from evotaste.open_tasks.core import Argument, Family, host_call, int_list

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    side = int_list(answer, "the answer", instance["n"], 0, 1)
    return float(sum(w for u, v, w in instance["edges"] if side[u] != side[v]))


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
    edges = [sorted((label[u], label[v])) + [rng.randint(1, p["weight"])] for u, v in pairs]
    rng.shuffle(edges)
    return {"n": n, "edges": edges}


def describe(p: dict) -> str:
    n, k = p["n"], p["degree"]
    if p["graph"] == "gnp":
        graph = (f"Each is a random graph with {n} vertices in which every pair of vertices is joined independently "
                 f"with probability {k / (n - 1):.4g} (about {k:g} edges per vertex)")
    else:
        graph = (f"Each is a random geometric graph: {n} points drawn uniformly in the unit square, two of them joined "
                 f"when they are closer than {math.sqrt(k / (math.pi * (n - 1))):.4g} (about {k:g} edges per "
                 f"vertex)")
    weight = "has weight 1" if p["weight"] == 1 else f"has an integer weight drawn uniformly from 1 to {p['weight']}"
    return f"{graph}; every edge {weight}, and the vertices are numbered in random order."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "gnp-n100-d6": {"graph": "gnp", "n": 100, "degree": 6, "weight": 1},
    "gnp-n100-d50": {"graph": "gnp", "n": 100, "degree": 50, "weight": 1},
    "gnp-n200-d10": {"graph": "gnp", "n": 200, "degree": 10, "weight": 1},
    "gnp-n300-d20-w100": {"graph": "gnp", "n": 300, "degree": 20, "weight": 100},
    "gnp-n400-d6-w10": {"graph": "gnp", "n": 400, "degree": 6, "weight": 10},
    "gnp-n800-d4": {"graph": "gnp", "n": 800, "degree": 4, "weight": 1},
    "geo-n300-d10-w10": {"graph": "geometric", "n": 300, "degree": 10, "weight": 10},
    "geo-n600-d6": {"graph": "geometric", "n": 600, "degree": 6, "weight": 1},
}

FAMILY = Family(
    name="max-cut", module="maxcut", function="cut",
    arguments=(Argument("n", "int", "the number of vertices, numbered 0 to n - 1"),
               Argument("edges", "list[list[int]]", "the edges, each as [u, v, w]: vertices u and v, u < v, joined "
                                                    "with weight w, a positive integer; no pair appears twice")),
    returns="list[int]",
    task="The function splits the vertices of a graph into two sides. The weight of the cut is the total weight of "
         "the edges whose two ends are on different sides; the larger it is, the better.",
    answer="a list `side` with one entry per vertex: `side[v]` is 0 or 1, the side of vertex v.",
    validity=("`side` is a list of n integers, each 0 or 1.",),
    better="for a heavier cut",
    example="`cut(4, [[0, 1, 3], [1, 2, 1], [2, 3, 2], [0, 2, 1]], 0)` could return `[0, 1, 0, 1]`: the edges "
            "[0, 1, 3], [1, 2, 1] and [2, 3, 2] join different sides, so the cut weighs 3 + 1 + 2 = 6.",
    sense="max", relative=True, epsilon=0.05, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
