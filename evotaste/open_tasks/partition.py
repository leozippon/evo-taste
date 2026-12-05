"""Graph partitioning: split the vertices of a weighted graph into k parts of nearly equal size (each part holds at
most `capacity` vertices, 3% above an equal share) so that the edges between parts weigh the least.

Instances are random geometric graphs (points in the unit square joined within a radius: meshes with small cuts along
their geometry, the classic shape of partitioning benchmarks) or graphs with planted groups (every pair joined with a
higher probability inside a hidden group than across groups), with integer weights and vertex numbers in random
order. No optimum is known; the reference value is the strong program's on the host with REFERENCE_EFFORT times its
search (its rounds extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import math
import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, int_list

REFERENCE_EFFORT = 8
IMBALANCE = 1.03  # a part's capacity, relative to an equal share


def capacity(n: int, k: int) -> int:
    return -(-n * round(100 * IMBALANCE) // (100 * k))  # ceil(1.03 n / k), in integers


def value(instance: dict, answer) -> float:
    n, k, cap = instance["n"], instance["k"], instance["capacity"]
    part = int_list(answer, "the answer", n, 0, k - 1)
    size = [0] * k
    for q in part:
        size[q] += 1
    for q, s in enumerate(size):
        if s > cap:
            raise Invalid(f"part {q} has {s} vertices, more than the capacity {cap}")
    return float(sum(w for u, v, w in instance["edges"] if part[u] != part[v]))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, d = p["n"], p["degree"]
    if p["graph"] == "geometric":
        r2 = d / (math.pi * (n - 1))
        pts = [(rng.random(), rng.random()) for _ in range(n)]
        pairs = [(u, v) for u in range(n) for v in range(u + 1, n)
                 if (pts[u][0] - pts[v][0]) ** 2 + (pts[u][1] - pts[v][1]) ** 2 < r2]
    elif p["graph"] == "planted":
        group = [v % p["groups"] for v in range(n)]
        inside = d * p["inside"] / (n / p["groups"] - 1)  # expected edges per vertex inside its group: d * inside
        across = d * (1 - p["inside"]) / (n - n / p["groups"])
        pairs = [(u, v) for u in range(n) for v in range(u + 1, n)
                 if rng.random() < (inside if group[u] == group[v] else across)]
    else:
        raise ValueError(f"unknown graph {p['graph']!r}")
    label = list(range(n))
    rng.shuffle(label)
    edges = [sorted((label[u], label[v])) + [rng.randint(1, p["weight"])] for u, v in pairs]
    rng.shuffle(edges)
    return {"n": n, "edges": edges, "k": p["k"], "capacity": capacity(n, p["k"])}


def describe(p: dict) -> str:
    n, d, k = p["n"], p["degree"], p["k"]
    if p["graph"] == "geometric":
        graph = (f"Each is a random geometric graph: {n} points drawn uniformly in the unit square, two of them joined "
                 f"when they are closer than {math.sqrt(d / (math.pi * (n - 1))):.4g} (about {d:g} edges per vertex)")
    else:
        g = p["groups"]
        graph = (f"Each is a random graph of {n} vertices in {g} hidden groups of {n // g}: two vertices of the same "
                 f"group are joined with probability {d * p['inside'] / (n / g - 1):.4g} and two of different groups "
                 f"with probability {d * (1 - p['inside']) / (n - n / g):.4g} (about {d:g} edges per vertex, "
                 f"{round(100 * p['inside'])}% of them inside the vertex's group)")
    weight = "has weight 1" if p["weight"] == 1 else f"has an integer weight drawn uniformly from 1 to {p['weight']}"
    return (f"{graph}; every edge {weight}, and the vertices are numbered in random order. The graph is split into "
            f"k = {k} parts of at most capacity = {capacity(n, k)} vertices each.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


# Geometric graphs of more than 350 vertices are split into 4 or 8 parts: in 2 parts the growing program's cut is two
# to four times the reference's and scores about 0.58; graphs with planted groups are split into 4 or 8 parts: in 2
# parts the growing program often finds the groups and scores about 0.78. Geometric graphs with about 6 edges per
# vertex fall apart into components, which makes the reference's cut tiny and the scale erratic.
SETTINGS = {
    "geo-n200-d8-k2": {"graph": "geometric", "n": 200, "degree": 8, "k": 2, "weight": 1},
    "geo-n250-d10-k4-w10": {"graph": "geometric", "n": 250, "degree": 10, "k": 4, "weight": 10},
    "geo-n300-d12-k8": {"graph": "geometric", "n": 300, "degree": 12, "k": 8, "weight": 1},
    "geo-n400-d10-k4": {"graph": "geometric", "n": 400, "degree": 10, "k": 4, "weight": 1},
    "geo-n500-d12-k8": {"graph": "geometric", "n": 500, "degree": 12, "k": 8, "weight": 1},
    "planted-n240-d8-k4": {"graph": "planted", "n": 240, "degree": 8, "k": 4, "groups": 4, "inside": 0.6, "weight": 1},
    "planted-n320-d8-k4": {"graph": "planted", "n": 320, "degree": 8, "k": 4, "groups": 8, "inside": 0.6, "weight": 1},
    "planted-n480-d10-k8-w10": {"graph": "planted", "n": 480, "degree": 10, "k": 8, "groups": 16, "inside": 0.6,
                                "weight": 10},
}


def draw(rng: random.Random) -> dict:
    """A setting for the training stream from the family's ranges (sizes around the fixed settings' and wider), never
    one of the fixed settings."""
    while True:
        weight = rng.choice([1, 10])
        if rng.random() < 0.6:
            n = rng.randrange(150, 501, 10)
            p = {"graph": "geometric", "n": n, "degree": rng.choice([8, 10, 12] if n <= 350 else [10, 12]),
                 "k": rng.choice([2, 4, 8] if n <= 350 else [4, 8]), "weight": weight}
        else:
            k = rng.choice([4, 8])
            groups = k * rng.choice([1, 2])
            n = rng.randrange(200, 501, 10)
            p = {"graph": "planted", "n": n - n % groups, "degree": rng.choice([8, 10]), "k": k, "groups": groups,
                 "inside": 0.6, "weight": weight}
        if p not in SETTINGS.values():
            return p


FAMILY = Family(
    name="graph-partition", module="partition", function="partition",
    arguments=(Argument("n", "int", "the number of vertices, numbered 0 to n - 1"),
               Argument("edges", "list[list[int]]", "the edges, each as [u, v, w]: vertices u and v, u < v, joined "
                                                    "with weight w, a positive integer; no pair appears twice"),
               Argument("k", "int", "the number of parts, at least 2"),
               Argument("capacity", "int", "the most vertices a part may hold; k * capacity is at least n")),
    returns="list[int]",
    task="The function splits the vertices of a graph into k parts, each holding at most `capacity` vertices. The cut "
         "is the total weight of the edges whose two ends are in different parts; the smaller it is, the better.",
    answer="a list `part` with one entry per vertex: `part[v]` is the part of vertex v, an integer from 0 to k - 1.",
    validity=("`part` is a list of n integers, each between 0 and k - 1;",
              "no part holds more than `capacity` vertices."),
    better="for a smaller cut",
    example="`partition(4, [[0, 1, 3], [1, 2, 1], [2, 3, 2], [0, 3, 1]], 2, 2, 0)` could return `[0, 1, 1, 0]`: "
            "parts 0 and 1 hold two vertices each, and the edges [0, 1, 3] and [2, 3, 2] join different parts, so the "
            "cut is 3 + 2 = 5.",
    sense="min", relative=True, epsilon=0.24, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
