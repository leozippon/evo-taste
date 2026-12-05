"""Graph bandwidth: number the vertices of a graph 0 to n - 1 so that the largest difference between the numbers of
adjacent vertices is least.

Instances are random geometric graphs (points in the unit square joined within a radius, as the sparsity patterns of
meshes are) or random graphs whose edges join vertices that are close in a hidden numbering (banded matrices), with
vertex numbers in random order. No optimum is known; the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the strong
program itself).
"""

from __future__ import annotations

import math
import random

from evotaste.open_tasks.core import Argument, Family, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    n, edges = instance["n"], instance["edges"]
    number = index_set(answer, "the answer", n, n)
    return float(max((abs(number[u] - number[v]) for u, v in edges), default=0))


def _pairs(p: dict, rng: random.Random) -> list[tuple[int, int]]:
    n = p["n"]
    if p["graph"] == "geometric":
        r2 = p["degree"] / (math.pi * (n - 1))
        pts = [(rng.random(), rng.random()) for _ in range(n)]
        return [(u, v) for u in range(n) for v in range(u + 1, n)
                if (pts[u][0] - pts[v][0]) ** 2 + (pts[u][1] - pts[v][1]) ** 2 < r2]
    if p["graph"] == "band":
        width, q = p["width"], p["degree"] / (2 * p["width"])
        return [(u, v) for u in range(n) for v in range(u + 1, min(n, u + width + 1)) if rng.random() < q]
    raise ValueError(f"unknown graph {p['graph']!r}")


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    pairs = _pairs(p, rng)
    n = p["n"]
    label = list(range(n))
    rng.shuffle(label)
    edges = [sorted((label[u], label[v])) for u, v in pairs]
    rng.shuffle(edges)
    return {"n": n, "edges": edges}


def describe(p: dict) -> str:
    n = p["n"]
    if p["graph"] == "geometric":
        graph = (f"Each is a random geometric graph: {n} points drawn uniformly in the unit square, two of them joined "
                 f"when they are closer than {math.sqrt(p['degree'] / (math.pi * (n - 1))):.4g} (about "
                 f"{p['degree']:g} edges per vertex)")
    else:
        graph = (f"Each is a random graph of {n} vertices placed in a hidden row, two vertices joined with probability "
                 f"{p['degree'] / (2 * p['width']):.4g} when at most {p['width']} places apart in the row and never "
                 f"otherwise")
    return f"{graph}; the vertices are numbered in random order."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


# Geometric graphs of degree 6 to 8 and up to 260 vertices, and band graphs of at least 150 vertices whose edge
# probability is at most 0.4: Cuthill and McKee's ordering scores about 0.78 to 0.8 with degree 10 or more than 260
# vertices (and in long thin bands), about 0.6 in short wide bands and about 0.53 in dense wide bands. Random trees were
# left out: Cuthill and McKee's width is about twice the reference's there, which puts the standard program at 0.60 to
# 0.63 while geometric graphs put it at 0.72 to 0.79, too far apart for one score map (and on trees of more than 250
# vertices the strong program stays far above its own longer run).
SETTINGS = {
    "geo-n150-d6": {"graph": "geometric", "n": 150, "degree": 6},
    "geo-n200-d7": {"graph": "geometric", "n": 200, "degree": 7},
    "geo-n250-d8": {"graph": "geometric", "n": 250, "degree": 8},
    "geo-n240-d6": {"graph": "geometric", "n": 240, "degree": 6},
    "band-n150-w20-d8": {"graph": "band", "n": 150, "width": 20, "degree": 8},
    "band-n200-w30-d6": {"graph": "band", "n": 200, "width": 30, "degree": 6},
    "band-n250-w15-d5": {"graph": "band", "n": 250, "width": 15, "degree": 5},
    "band-n300-w25-d7": {"graph": "band", "n": 300, "width": 25, "degree": 7},
}


def draw(rng: random.Random) -> dict:
    """A setting from the family's ranges (sizes around the fixed settings' and wider), never one of the fixed
    settings."""
    while True:
        if rng.random() < 0.5:
            p = {"graph": "geometric", "n": rng.randrange(120, 261, 10), "degree": rng.choice([6, 7, 8])}
        else:
            degree = rng.randint(4, 8)  # an edge probability of degree / (2 width), at most 0.4
            p = {"graph": "band", "n": rng.randrange(150, 311, 10), "width": rng.randint(10, 30), "degree": degree}
        if p not in SETTINGS.values():
            return p


FAMILY = Family(
    name="bandwidth", module="bandwidth", function="number",
    arguments=(Argument("n", "int", "the number of vertices, 0 to n - 1"),
               Argument("edges", "list[list[int]]", "the edges, each as [u, v] with u < v; no pair appears twice")),
    returns="list[int]",
    task="The function gives the vertices of a graph new numbers 0 to n - 1, each number to one vertex. The width of a "
         "numbering is the largest difference between the new numbers of two vertices joined by an edge; the smaller "
         "it is, the better.",
    answer="a list `number` with one entry per vertex: `number[v]` is the new number of vertex v; every number from 0 "
           "to n - 1 is used once.",
    validity=("`number` is a list of n distinct integers, each between 0 and n - 1.",),
    better="for a smaller width",
    example="`number(4, [[0, 1], [0, 2], [0, 3], [2, 3]], 0)` could return `[1, 3, 0, 2]`: the edges join new numbers "
            "1 and 3, 1 and 0, 1 and 2, 0 and 2, so the width is 2.",
    sense="min", relative=True, epsilon=0.08, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
