"""Range assignment: give every point of a wireless network a transmission power so that every point can reach every
other through a chain of points, with the least total power.

Instances in the manner of Kirousis et al.'s and Montemanni and Gambardella's: integer points in a 1000 x 1000 square,
uniform or in clusters, power growing with the square of the distance reached. No optimum is known; the reference
value is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the
candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, clustered_point, host_call, int_list

REFERENCE_EFFORT = 8
SIDE = 1000
LIMIT = 2 * SIDE * SIDE  # the largest squared distance in the square


def value(instance: dict, answer) -> float:
    points = instance["points"]
    n = len(points)
    power = int_list(answer, "the answer", n, 0, LIMIT)
    reach = [[j for j in range(n) if j != i and (points[i][0] - points[j][0]) ** 2
              + (points[i][1] - points[j][1]) ** 2 <= power[i]] for i in range(n)]
    back = [[] for _ in range(n)]
    for i, js in enumerate(reach):
        for j in js:
            back[j].append(i)
    for arcs, direction in ((reach, "reached from"), (back, "able to reach")):
        seen, stack = {0}, [0]
        while stack:
            for j in arcs[stack.pop()]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        if len(seen) < n:
            missing = min(set(range(n)) - seen)
            raise Invalid(f"point {missing} is not {direction} point 0 through a chain of points")
    return float(sum(power))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    if p["clusters"]:
        centres = [(rng.uniform(0, SIDE), rng.uniform(0, SIDE)) for _ in range(p["clusters"])]
        points = [clustered_point(centres, p["spread"], SIDE + 1, rng) for _ in range(p["n"])]
    else:
        points = [[rng.randint(0, SIDE), rng.randint(0, SIDE)] for _ in range(p["n"])]
    return {"points": points}


def describe(p: dict) -> str:
    where = ("drawn uniformly" if not p["clusters"] else
             f"normally distributed with standard deviation {p['spread']} around {p['clusters']} centres drawn "
             f"uniformly (rounded, and moved onto the square if outside)")
    return f"Each has {p['n']} points with integer coordinates from 0 to 1000, {where}."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # tight clusters make the longest line between them, and so the trivial power, far larger than the rest
    "n50-uniform": {"n": 50, "clusters": 0},
    "n80-uniform": {"n": 80, "clusters": 0},
    "n100-uniform": {"n": 100, "clusters": 0},
    "n150-uniform": {"n": 150, "clusters": 0},
    "n200-uniform": {"n": 200, "clusters": 0},
    "n200-clustered": {"n": 200, "clusters": 4, "spread": 150},
    "n250-uniform": {"n": 250, "clusters": 0},
    "n300-uniform": {"n": 300, "clusters": 0},
}

FAMILY = Family(
    name="range-assignment", module="ranges", function="transmit",
    arguments=(Argument("points", "list[list[int]]", "the points [x, y] of the network"),),
    returns="list[int]",
    task="The function gives every point i a power p[i]: point i reaches point j if (xi - xj)^2 + (yi - yj)^2 <= "
         "p[i], the square of their distance. Reaching need not go both ways. Every point must be able to reach "
         "every other point through a chain of points, each reaching the next. The smaller the sum of the powers, "
         "the better.",
    answer="a list `power` with one entry per point, in the order of `points`: `power[i]` is the power of point i, "
           "an integer.",
    validity=("`power` is a list of len(points) integers, each between 0 and 2000000;",
              "every point can reach every other point through a chain of points, each reaching the next."),
    better="for a smaller sum of powers",
    example="`transmit([[0, 0], [3, 0], [3, 4]], 0)` could return `[9, 16, 16]`: 0 reaches 1 (squared distance 9), "
            "1 reaches 0 and 2 (9 and 16), and 2 reaches 1 (16), so every point reaches every other; the sum is 41. "
            "`[9, 9, 16]` would leave point 2 unreachable: 1 would need 16 and 0 would need 25 to reach it.",
    sense="min", relative=True, epsilon=0.02, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
