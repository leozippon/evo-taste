"""Graph colouring: colour the vertices of a graph with as few colours as possible so that adjacent vertices differ.

Instances are random graphs: every pair of vertices joined independently with a given probability, as in Johnson et
al.'s random colouring benchmarks. No optimum is known; the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the strong
program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, groups, host_call, int_list

REFERENCE_EFFORT = 4  # not 8 as elsewhere: see SETTINGS


def value(instance: dict, answer) -> float:
    n = instance["n"]
    colour = int_list(answer, "the answer", n, 0, n - 1)
    for u, v in instance["edges"]:
        if colour[u] == colour[v]:
            raise Invalid(f"vertices {u} and {v} are joined and both have colour {colour[u]}")
    return float(len(set(colour)))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, q = p["n"], p["p"]
    edges = [[u, v] for u in range(n) for v in range(u + 1, n) if rng.random() < q]
    rng.shuffle(edges)
    return {"n": n, "edges": edges}


def describe(p: dict) -> str:
    return (f"Each is a random graph with {p['n']} vertices in which every pair is joined independently with "
            f"probability {p['p']:g}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


# Random graphs of 80 to 150 vertices and densities 0.3 to 0.6: DSATUR then needs 15 to 28% more colours than the
# reference. On sparser graphs it needs only one more of about five colours; on graphs of 160 vertices and more the
# strong program often ends a colour above its own longer run. With 10 to 30 colours one colour is 3 to 10% of the
# value, a large step on the score's scale, so the reference is the strong program at four times its search: at eight
# times it ended a colour lower on about one instance in nine. Graphs with hidden colour classes were left out: by the
# density, DSATUR either finds the hidden colouring itself or needs twice its colours.
SETTINGS = {
    "n80-p0.3": {"n": 80, "p": 0.3},
    "n80-p0.5": {"n": 80, "p": 0.5},
    "n100-p0.4": {"n": 100, "p": 0.4},
    "n100-p0.6": {"n": 100, "p": 0.6},
    "n120-p0.3": {"n": 120, "p": 0.3},
    "n120-p0.5": {"n": 120, "p": 0.5},
    "n140-p0.4": {"n": 140, "p": 0.4},
    "n140-p0.6": {"n": 140, "p": 0.6},
}


def draw(rng: random.Random) -> dict:
    """A setting from the family's ranges (sizes around the fixed settings' and wider). It may be one of the fixed
    settings: problems.draw_setting draws again then."""
    p = {"n": rng.randrange(80, 151, 5), "p": rng.choice([0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6])}
    return p


FAMILY = Family(
    name="colouring", module="colouring", function="colour",
    arguments=(Argument("n", "int", "the number of vertices, numbered 0 to n - 1"),
               Argument("edges", "list[list[int]]", "the edges, each as [u, v] with u < v; no pair appears twice")),
    returns="list[int]",
    task="The function gives every vertex of a graph a colour, an integer, so that the two ends of every edge have "
         "different colours. The fewer different colours it uses, the better.",
    answer="a list `colour` with one entry per vertex: `colour[v]` is the colour of vertex v, an integer from 0 to "
           "n - 1.",
    validity=("`colour` is a list of n integers, each between 0 and n - 1;",
              "the two ends of every edge have different colours."),
    better="for fewer colours",
    example="`colour(5, [[0, 1], [1, 2], [2, 3], [3, 4], [0, 4]], 0)` could return `[3, 0, 3, 1, 0]`: every edge "
            "joins two different colours, and the colours used are 0, 1 and 3, so three colours.",
    sense="min", relative=True, epsilon=0.022, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=groups)
