"""Graph drawing: put the vertices of a graph on distinct points of an integer grid so that as few pairs of its edges,
drawn as straight segments, cross as possible (the rectilinear crossing number, as in the graph drawing contests).

Instances are random graphs with a given number of vertices and 2.5 to 3.5 edges per vertex, each edge a pair of
distinct vertices drawn uniformly without repetition. Four of the eight settings have more edges than a planar graph of
their size can have; the other four could be planar by their number of edges, but random graphs this dense almost never
are (none of 200 instances per setting was), so every drawing has crossings in practice. Counting the crossings of a
drawing is easy; finding the fewest is not known to be possible by any table or linear program, the geometry being
continuous in all but the grid. No optimum is known; the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the strong
program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, int_list, list_of

REFERENCE_EFFORT = 8


def turn(p, q, r) -> int:
    """The sign of the turn from p to q to r: 1 left, -1 right, 0 straight."""
    cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (cross > 0) - (cross < 0)


def between(p, q, r) -> bool:
    """For r on the line through p and q: whether it lies on the segment from p to q."""
    return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])


def cross(points, e, f) -> bool:
    """Whether edges e and f have a common point that is not a vertex they share."""
    a, b = e
    c, d = f
    shared = {a, b} & {c, d}
    if shared:
        u = shared.pop()
        v, w = points[b if a == u else a], points[d if c == u else c]
        u = points[u]
        return turn(u, v, w) == 0 and (v[0] - u[0]) * (w[0] - u[0]) + (v[1] - u[1]) * (w[1] - u[1]) > 0
    p, q, r, s = points[a], points[b], points[c], points[d]
    t1, t2, t3, t4 = turn(p, q, r), turn(p, q, s), turn(r, s, p), turn(r, s, q)
    if t1 != t2 and t3 != t4 and 0 not in (t1, t2, t3, t4):
        return True
    return ((t1 == 0 and between(p, q, r)) or (t2 == 0 and between(p, q, s)) or (t3 == 0 and between(r, s, p))
            or (t4 == 0 and between(r, s, q)))


def value(instance: dict, answer) -> float:
    n, edges, size = instance["n"], instance["edges"], instance["size"]
    points = [tuple(int_list(p, f"the answer[{i}]", 2, 0, size))
              for i, p in enumerate(list_of(answer, "the answer", n))]
    if len(set(points)) < n:
        raise Invalid("two vertices are on the same point")
    return float(sum(cross(points, edges[i], edges[j]) for i in range(len(edges)) for j in range(i + 1, len(edges))))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n = p["n"]
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
    edges = sorted(rng.sample(pairs, p["m"]))
    return {"n": n, "edges": [list(e) for e in edges], "size": p["size"]}


def describe(p: dict) -> str:
    return (f"Each has {p['n']} vertices and {p['m']} edges, drawn uniformly among all pairs of distinct vertices "
            f"without repetition, on a grid of size {p['size']}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "n30-m90": {"n": 30, "m": 90, "size": 60},
    "n40-m100": {"n": 40, "m": 100, "size": 80},
    "n40-m140": {"n": 40, "m": 140, "size": 80},
    "n50-m130": {"n": 50, "m": 130, "size": 100},
    "n50-m160": {"n": 50, "m": 160, "size": 100},
    "n60-m150": {"n": 60, "m": 150, "size": 120},
    "n60-m200": {"n": 60, "m": 200, "size": 120},
    "n70-m180": {"n": 70, "m": 180, "size": 140},
}

FAMILY = Family(
    name="graph-drawing", module="drawing", function="draw",
    arguments=(Argument("n", "int", "the number of vertices, 0 to n - 1"),
               Argument("edges", "list[list[int]]", "the edges, each a pair [u, v] of distinct vertices, no pair "
                                                    "twice"),
               Argument("size", "int", "the grid: the points [x, y] with integers 0 <= x, y <= size")),
    returns="list[list[int]]",
    task="The function puts each vertex on its own point of the grid. Every edge is drawn as the straight segment "
         "between the points of its two vertices. Two edges cross when their segments have a common point that is "
         "not a vertex they share; this includes segments that only touch, an edge running through an end of "
         "another edge, and two edges from one vertex that run along each other. The fewer pairs of edges that "
         "cross, the better.",
    answer="a list of n points `[x, y]`, the i-th the point of vertex i, two integers each.",
    validity=("the answer is a list of n lists of two integers, each between 0 and size;",
              "no two vertices are on the same point."),
    better="for fewer crossing pairs",
    example="`draw(4, [[0, 2], [1, 3]], 2, 0)` could return `[[0, 0], [0, 2], [2, 0], [2, 2]]`: the two edges run "
            "along the bottom and the top of the square and do not cross. `[[0, 0], [2, 0], [2, 2], [0, 2]]` would "
            "draw the two diagonals, which cross once; `[[0, 0], [0, 0], [2, 2], [0, 2]]` would put two vertices on "
            "one point.",
    sense="min", relative=True, epsilon=1.0, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
