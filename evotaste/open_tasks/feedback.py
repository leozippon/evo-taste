"""Feedback vertex set: remove as few vertices of a directed graph as possible so that no cycle remains.

Instances are random directed graphs (each arc a distinct ordered pair of distinct vertices, drawn uniformly) with an
average out-degree set by the setting, as in Galinier, Lemamou and Bouzidi's random sets. No optimum is known; the
reference value is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the
candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, chosen, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    n, arcs = instance["n"], instance["arcs"]
    removed = set(index_set(answer, "the answer", n))
    after = [[] for _ in range(n)]
    before = [0] * n
    for u, v in arcs:
        if u not in removed and v not in removed:
            after[u].append(v)
            before[v] += 1
    ready = [v for v in range(n) if v not in removed and not before[v]]
    done = 0
    while ready:  # the kept vertices in an order where every kept arc goes forward, while there is one
        u = ready.pop()
        done += 1
        for v in after[u]:
            before[v] -= 1
            if not before[v]:
                ready.append(v)
    if done < n - len(removed):
        raise Invalid("the vertices kept, with the arcs between them, still contain a cycle")
    return float(len(removed))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n = p["n"]
    arcs = []
    for k in rng.sample(range(n * (n - 1)), round(n * p["degree"])):
        u, v = divmod(k, n - 1)
        arcs.append([u, v + (v >= u)])
    return {"n": n, "arcs": arcs}


def describe(p: dict) -> str:
    return (f"Each graph has {p['n']} vertices and {round(p['n'] * p['degree'])} arcs (an average of {p['degree']} "
            f"leaving each vertex), each a distinct ordered pair of distinct vertices drawn uniformly.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # small sparse graphs keep few vertices to remove, so that one more costs much of the score
    "n100-d5": {"n": 100, "degree": 5},
    "n150-d4": {"n": 150, "degree": 4},
    "n200-d3": {"n": 200, "degree": 3},
    "n200-d6": {"n": 200, "degree": 6},
    "n250-d5": {"n": 250, "degree": 5},
    "n300-d2.5": {"n": 300, "degree": 2.5},
    "n300-d4": {"n": 300, "degree": 4},
    "n400-d3": {"n": 400, "degree": 3},
}

FAMILY = Family(
    name="feedback-vertex-set", module="feedback", function="cut",
    arguments=(Argument("n", "int", "the number of vertices, numbered 0 to n - 1"),
               Argument("arcs", "list[list[int]]", "the arcs, each as [u, v]: an arc from vertex u to vertex v")),
    returns="list[int]",
    task="The function removes vertices of a directed graph so that the vertices kept, with the arcs between them, "
         "contain no cycle: no path of arcs leads from a kept vertex back to itself. The fewer vertices removed, the "
         "better.",
    answer="the list of the vertices removed, in any order.",
    validity=("the answer is a list of distinct integers, each between 0 and n - 1;",
              "the vertices not in it, with the arcs between them, contain no cycle."),
    better="for fewer vertices removed",
    example="`cut(3, [[0, 1], [1, 2], [2, 0], [1, 0]], 0)` could return `[0]`: without vertex 0 only the arc from 1 to "
            "2 is left, and it closes no cycle. `[2]` would leave the cycle 0 -> 1 -> 0.",
    sense="min", relative=True, epsilon=0.06, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=chosen)
