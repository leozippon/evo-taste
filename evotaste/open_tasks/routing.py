"""Congested routing: send every commodity along one path of a road grid so that the roads, which cost more when loaded
beyond their capacity, cost as little as possible in all.

Instances are square grids with integer road lengths and capacities drawn uniformly, and commodities between random
pairs of distinct crossings with small integer demands, in the manner of unsplittable traffic assignment. No optimum
is known; the reference value is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds
extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, int_list, list_of

REFERENCE_EFFORT = 8
PENALTY = 10  # per unit of load beyond a road's capacity, squared


def value(instance: dict, answer) -> float:
    n, roads, commodities = instance["n"], instance["roads"], instance["commodities"]
    index = {}
    for e, (u, v, _, _) in enumerate(roads):
        index[(u, v)] = index[(v, u)] = e
    load = [0] * len(roads)
    for k, (path, (s, t, d)) in enumerate(zip(list_of(answer, "the answer", len(commodities)), commodities)):
        path = int_list(path, f"the answer[{k}]", None, 0, n - 1)
        if not 2 <= len(path) <= n:
            raise Invalid(f"the path of commodity {k} has {len(path)} crossings, not 2 to n = {n}")
        if path[0] != s or path[-1] != t:
            raise Invalid(f"the path of commodity {k} runs from {path[0]} to {path[-1]}, not from {s} to {t}")
        for a, b in zip(path, path[1:]):
            e = index.get((a, b))
            if e is None:
                raise Invalid(f"the path of commodity {k} goes from {a} to {b}, which no road joins")
            load[e] += d
    return float(sum(length * x + PENALTY * max(0, x - capacity) ** 2
                     for (_, _, length, capacity), x in zip(roads, load)))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    side, lo, hi = p["side"], *p["capacity"]
    roads = []
    for r in range(side):
        for c in range(side):
            v = r * side + c
            for w in ([v + 1] if c + 1 < side else []) + ([v + side] if r + 1 < side else []):
                roads.append([v, w, rng.randint(1, 9), rng.randint(lo, hi)])
    commodities = []
    for _ in range(p["commodities"]):
        s, t = rng.sample(range(side * side), 2)
        commodities.append([s, t, rng.randint(1, 3)])
    return {"n": side * side, "roads": roads, "commodities": commodities}


def describe(p: dict) -> str:
    side, (lo, hi) = p["side"], p["capacity"]
    return (f"Each grid has {side} x {side} crossings, crossing r * {side} + c in row r and column c, and a road "
            f"between every two neighbouring crossings of a row or a column, listed row by row; every length is an "
            f"integer drawn uniformly from 1 to 9 and every capacity one from {lo} to {hi}. There are "
            f"{p['commodities']} commodities, each between two distinct crossings drawn uniformly, with a demand drawn "
            f"uniformly from 1 to 3.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # on smaller grids (10 x 10, or 12 x 12 with fewer commodities) the search stays further from its best
    "g12-k150-c8-16": {"side": 12, "commodities": 150, "capacity": [8, 16]},
    "g15-k100-c3-6": {"side": 15, "commodities": 100, "capacity": [3, 6]},
    "g15-k200-c6-12": {"side": 15, "commodities": 200, "capacity": [6, 12]},
    "g16-k160-c4-8": {"side": 16, "commodities": 160, "capacity": [4, 8]},
    "g18-k150-c4-8": {"side": 18, "commodities": 150, "capacity": [4, 8]},
    "g20-k150-c3-6": {"side": 20, "commodities": 150, "capacity": [3, 6]},
    "g20-k200-c4-10": {"side": 20, "commodities": 200, "capacity": [4, 10]},
    "g22-k250-c6-12": {"side": 22, "commodities": 250, "capacity": [6, 12]},
}

FAMILY = Family(
    name="congested-routing", module="routing", function="send",
    arguments=(Argument("n", "int", "the number of crossings, numbered 0 to n - 1"),
               Argument("roads", "list[list[int]]", "the roads, each as [u, v, length, capacity]: it joins crossings u "
                                                    "and v and can be used both ways"),
               Argument("commodities", "list[list[int]]", "the commodities, each as [s, t, demand]: `demand` units go "
                                                          "from crossing s to crossing t")),
    returns="list[list[int]]",
    task="The function sends every commodity along one path of roads from its s to its t. A road's load is the sum of "
         "the demands of the commodities whose paths use it, counted once per use in either direction. A road of "
         "length l and capacity c with load x costs l * x + 10 * max(0, x - c)^2: its length per unit carried, and "
         "a charge that grows with the square of the load beyond its capacity. The lower the total cost of all roads, "
         "the better.",
    answer="a list `paths` with one entry per commodity, in the order of `commodities`: `paths[k]` lists the "
           "crossings of commodity k's path from its s to its t, both included.",
    validity=("`paths` has len(commodities) entries, each a list of 2 to n integers between 0 and n - 1;",
              "`paths[k]` starts at commodity k's s and ends at its t;",
              "every two consecutive crossings of a path are joined by a road."),
    better="for a lower total cost",
    example="`send(3, [[0, 1, 2, 1], [1, 2, 2, 1], [0, 2, 5, 1]], [[0, 2, 1], [0, 2, 1]], 0)` could return "
            "`[[0, 1, 2], [0, 2]]`: each road carries one unit, within its capacity, so the cost is 2 + 2 + 5 = 9. "
            "`[[0, 1, 2], [0, 1, 2]]` would load roads 0-1 and 1-2 with 2 units each, costing 2 * (2 * 2 + 10) = 28.",
    sense="min", relative=True, epsilon=0.08, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
