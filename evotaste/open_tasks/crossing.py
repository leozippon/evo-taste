"""Layered crossing minimisation: order the vertices of each layer of a layered graph so that the fewest edges cross.

Instances are random layered graphs in the manner of Junger and Mutzel's: layers of 10 to 40 vertices, each vertex of
a layer joined to a few distinct vertices of the next. No optimum is known; the reference value is the strong program's
on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse
than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, index_set, host_call, list_of

REFERENCE_EFFORT = 8


def crossings(layers: list[int], edges: list[list[int]], position: list[list[int]]) -> int:
    """The number of pairs of edges between the same two layers that cross, given each vertex's position in its layer:
    for the edges sorted by their upper end, the pairs whose lower ends are in the other order."""
    by_layer = [[] for _ in layers]
    for l, u, v in edges:
        by_layer[l].append((position[l][u], position[l + 1][v]))
    total = 0
    for l, pairs in enumerate(by_layer):
        tree = [0] * (layers[l + 1] + 1 if l + 1 < len(layers) else 1)  # counts of lower ends seen, by position
        for seen, (_, b) in enumerate(sorted(pairs)):
            at, below = b + 1, 0  # lower ends seen at positions up to b
            while at > 0:
                below += tree[at]
                at -= at & -at
            total += seen - below
            at = b + 1
            while at < len(tree):
                tree[at] += 1
                at += at & -at
    return total


def value(instance: dict, answer) -> float:
    layers, edges = instance["layers"], instance["edges"]
    rows = list_of(answer, "the answer", len(layers))
    position = []
    for l, w in enumerate(layers):
        place = [0] * w
        for i, v in enumerate(index_set(rows[l], f"the answer[{l}]", w, w)):
            place[v] = i
        position.append(place)
    return float(crossings(layers, edges, position))


def canonical(answer: list[list[int]]) -> list[list[int]]:
    """A drawing and its mirror image (every layer reversed) cross the same edges: the smaller of the two."""
    return min(answer, [row[::-1] for row in answer])


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    lo, hi = p["width"]
    layers = [rng.randint(lo, hi) for _ in range(p["layers"])]
    edges = []
    for l in range(p["layers"] - 1):
        for u in range(layers[l]):
            for v in rng.sample(range(layers[l + 1]), min(layers[l + 1], rng.randint(1, p["degree"]))):
                edges.append([l, u, v])
    rng.shuffle(edges)
    return {"layers": layers, "edges": edges}


def describe(p: dict) -> str:
    lo, hi = p["width"]
    return (f"Each has {p['layers']} layers of {lo} to {hi} vertices (drawn uniformly); every vertex of a layer but "
            f"the last is joined to 1 to {p['degree']} (drawn uniformly) distinct vertices of the next layer, drawn "
            f"uniformly.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # sparse drawings (each vertex joined to 1 or 2 below) of many layers leave the search far from its best
    "l4-w15-25-d2": {"layers": 4, "width": [15, 25], "degree": 2},
    "l4-w30-40-d3": {"layers": 4, "width": [30, 40], "degree": 3},
    "l6-w10-20-d2": {"layers": 6, "width": [10, 20], "degree": 2},
    "l6-w20-30-d3": {"layers": 6, "width": [20, 30], "degree": 3},
    "l6-w15-20-d4": {"layers": 6, "width": [15, 20], "degree": 4},
    "l8-w10-20-d3": {"layers": 8, "width": [10, 20], "degree": 3},
    "l10-w15-25-d3": {"layers": 10, "width": [15, 25], "degree": 3},
    "l12-w10-15-d3": {"layers": 12, "width": [10, 15], "degree": 3},
}

FAMILY = Family(
    name="layered-crossing", module="crossing", function="arrange",
    arguments=(Argument("layers", "list[int]", "`layers[l]` is the number of vertices of layer l, numbered 0 to "
                                               "layers[l] - 1"),
               Argument("edges", "list[list[int]]", "the edges, each as [l, u, v]: it joins vertex u of layer l to "
                                                    "vertex v of layer l + 1")),
    returns="list[list[int]]",
    task="The function draws a layered graph: the layers are horizontal lines one above the other, the vertices of a "
         "layer are points on its line in an order the function chooses, and every edge is a straight segment between "
         "two consecutive layers. Two edges between the same two layers cross when their ends are in opposite orders "
         "on the two lines; edges that share an end do not cross. The fewer pairs of edges cross, the better.",
    answer="a list `order` with one list per layer: `order[l]` holds the vertices of layer l from left to right.",
    validity=("`order` is a list of len(layers) lists;",
              "`order[l]` holds each of the integers 0 to layers[l] - 1 once."),
    better="for fewer crossings",
    example="`arrange([2, 2], [[0, 0, 1], [0, 1, 0]], 0)` could return `[[0, 1], [1, 0]]`: vertex 0 of layer 0 is "
            "left of vertex 1, and vertex 1 of layer 1 left of vertex 0, so the two edges do not cross. "
            "`[[0, 1], [0, 1]]` would draw them crossing once.",
    sense="min", relative=True, epsilon=0.3, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
