"""Steiner tree in graphs: choose edges of a weighted graph that connect all given terminals, at least total weight.

Instances are connected random graphs in the manner of SteinLib's sets: a random spanning tree plus random extra edges,
grids, or geometric graphs (points joined to their nearest neighbours, weighted by distance), with vertex numbers in
random order and random terminals. No optimum is known; the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search.
"""

from __future__ import annotations

import math
import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    n, edges, terminals = instance["n"], instance["edges"], instance["terminals"]
    chosen = index_set(answer, "the answer", len(edges))
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for j in chosen:
        u, v, _ = edges[j]
        parent[root(u)] = root(v)
    first = root(terminals[0])
    for t in terminals[1:]:
        if root(t) != first:
            raise Invalid(f"terminal {t} is not connected to terminal {terminals[0]} by the edges chosen")
    return float(sum(edges[j][2] for j in chosen))


def _pairs(p: dict, rng: random.Random) -> list[tuple[int, int, int]]:
    """Edges (u, v, w) of the setting's graph on vertices 0..n-1, connected, before relabelling."""
    if p["graph"] == "random":
        n, w = p["n"], p["weight"]
        edges = {tuple(sorted((v, rng.randrange(v)))) for v in range(1, n)}  # a random recursive spanning tree
        while len(edges) < p["edges"]:
            u, v = rng.sample(range(n), 2)
            edges.add((min(u, v), max(u, v)))
        return [(u, v, rng.randint(1, w)) for u, v in sorted(edges)]
    if p["graph"] == "grid":
        side, w = p["side"], p["weight"]
        out = []
        for r in range(side):
            for c in range(side):
                v = r * side + c
                if c + 1 < side:
                    out.append((v, v + 1, rng.randint(1, w)))
                if r + 1 < side:
                    out.append((v, v + side, rng.randint(1, w)))
        return out
    if p["graph"] == "geometric":
        n, k = p["n"], p["neighbours"]
        pts = [(rng.random(), rng.random()) for _ in range(n)]

        def dist(u, v):
            return max(1, round(1000 * math.dist(pts[u], pts[v])))

        edges = set()
        for u in range(n):
            for v in sorted((v for v in range(n) if v != u), key=lambda v: dist(u, v))[:k]:
                edges.add((min(u, v), max(u, v)))
        parent = list(range(n))  # join the components, each time by the shortest edge between two of them

        def root(x):
            while parent[x] != x:
                x = parent[x]
            return x

        for u, v in edges:
            parent[root(u)] = root(v)
        for d, u, v in sorted((dist(u, v), u, v) for u in range(n) for v in range(u + 1, n)):
            if root(u) != root(v):
                parent[root(u)] = root(v)
                edges.add((u, v))
        return [(u, v, dist(u, v)) for u, v in sorted(edges)]
    raise ValueError(f"unknown graph {p['graph']!r}")


def vertices(p: dict) -> int:
    return p["side"] ** 2 if p["graph"] == "grid" else p["n"]


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    pairs = _pairs(p, rng)
    n = vertices(p)
    label = list(range(n))
    rng.shuffle(label)
    edges = [sorted((label[u], label[v])) + [w] for u, v, w in pairs]
    rng.shuffle(edges)
    return {"n": n, "edges": edges, "terminals": sorted(rng.sample(range(n), p["terminals"]))}


def describe(p: dict) -> str:
    t = p["terminals"]
    if p["graph"] == "random":
        graph = (f"Each is a random connected graph with {p['n']} vertices and {p['edges']} edges (a random spanning "
                 f"tree plus edges between random pairs of vertices), with integer weights drawn uniformly from 1 to "
                 f"{p['weight']}")
    elif p["graph"] == "grid":
        graph = (f"Each is a {p['side']} x {p['side']} grid graph (every vertex joined to its horizontal and vertical "
                 f"neighbours) with integer weights drawn uniformly from 1 to {p['weight']}")
    else:
        graph = (f"Each is a geometric graph: {p['n']} points drawn uniformly in the unit square, each joined to its "
                 f"{p['neighbours']} nearest points (and components joined by their shortest connections), an edge "
                 f"weighing 1000 times its length, rounded")
    return f"{graph}; the vertices are numbered in random order and {t} of them, drawn at random, are the terminals."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "random-n150-m300-t30": {"graph": "random", "n": 150, "edges": 300, "terminals": 30, "weight": 10},
    "random-n200-m400-t20": {"graph": "random", "n": 200, "edges": 400, "terminals": 20, "weight": 10},
    "random-n300-m600-t30-w100": {"graph": "random", "n": 300, "edges": 600, "terminals": 30, "weight": 100},
    "random-n500-m1000-t25": {"graph": "random", "n": 500, "edges": 1000, "terminals": 25, "weight": 10},
    "random-n500-m1250-t125": {"graph": "random", "n": 500, "edges": 1250, "terminals": 125, "weight": 10},
    "grid-15-t20": {"graph": "grid", "side": 15, "terminals": 20, "weight": 100},
    "grid-20-t40": {"graph": "grid", "side": 20, "terminals": 40, "weight": 100},
    "geometric-n300-k5-t30": {"graph": "geometric", "n": 300, "neighbours": 5, "terminals": 30},
}


def draw(rng: random.Random) -> dict:
    """A setting for the training stream, from ranges around the fixed settings: wider in size and in the continuous
    parameters, on the shapes the notes above keep in the standard program's band."""
    shape = rng.randrange(3)
    if shape == 0:
        n = rng.randint(150, 500)
        return {"graph": "random", "n": n, "edges": round(n * rng.uniform(2, 2.5)),
                "terminals": rng.randint(20, min(125, n // 4)), "weight": rng.choice([10, 100])}
    if shape == 1:
        return {"graph": "grid", "side": rng.randint(12, 20), "terminals": rng.randint(15, 40), "weight": 100}
    return {"graph": "geometric", "n": rng.randint(200, 400), "neighbours": rng.choice([4, 5, 6]),
            "terminals": rng.randint(20, 40)}

FAMILY = Family(
    name="steiner-tree", module="steiner", function="connect",
    arguments=(Argument("n", "int", "the number of vertices, numbered 0 to n - 1"),
               Argument("edges", "list[list[int]]", "the edges, each as [u, v, w]: vertices u and v, u < v, joined "
                                                    "with weight w, a positive integer; the graph is connected"),
               Argument("terminals", "list[int]", "the vertices to connect, at least two, distinct")),
    returns="list[int]",
    task="The function chooses edges of a weighted graph that connect all the terminals: along the chosen edges, "
         "every terminal must be reachable from every other (other vertices may be used on the way). The smaller "
         "the total weight of the chosen edges, the better.",
    answer="the list of the indices into `edges` of the chosen edges, in any order.",
    validity=("the answer is a list of distinct integers, each between 0 and len(edges) - 1;",
              "every terminal can be reached from every other terminal along the chosen edges."),
    better="for a smaller total weight",
    example="`connect(4, [[0, 1, 2], [1, 2, 2], [0, 3, 1], [2, 3, 5], [1, 3, 1]], [0, 2], 0)` could return "
            "`[2, 4, 1]`: the edges [0, 3, 1], [1, 3, 1] and [1, 2, 2] join terminals 0 and 2 through vertices 3 and "
            "1, with total weight 1 + 1 + 2 = 4.",
    sense="min", relative=True, epsilon=0.001, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
