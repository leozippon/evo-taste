"""Fixed-charge transportation: ship goods from sources to sinks, paying per unit on each route and a fixed charge for
every route used, as cheaply as possible.

Instances are balanced problems in the manner of Sun et al.'s and Roberti et al.'s: integer supplies and demands,
integer costs per unit and fixed charges drawn uniformly, the fixed charges set by the setting from small to large
against what the units shipped on a route cost. No optimum is known; the reference value is the strong program's on
the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than
the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, int_list, list_of

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    supplies, demands, costs, fixed = instance["supplies"], instance["demands"], instance["costs"], instance["fixed"]
    total = sum(supplies)
    rows = [int_list(row, f"the answer[{i}]", len(demands), 0, total)
            for i, row in enumerate(list_of(answer, "the answer", len(supplies)))]
    for i, (row, s) in enumerate(zip(rows, supplies)):
        if sum(row) != s:
            raise Invalid(f"source {i} ships {sum(row)} units, not its supply {s}")
    for j, d in enumerate(demands):
        got = sum(row[j] for row in rows)
        if got != d:
            raise Invalid(f"sink {j} receives {got} units, not its demand {d}")
    return float(sum(x * c + (f if x else 0) for row, cr, fr in zip(rows, costs, fixed)
                     for x, c, f in zip(row, cr, fr)))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    m, n = p["sources"], p["sinks"]
    demands = [rng.randint(10, 50) for _ in range(n)]
    total = sum(demands)
    weights = [rng.uniform(1, 2) for _ in range(m)]
    supplies = [int(total * w / sum(weights)) for w in weights]
    supplies[-1] += total - sum(supplies)
    lo, hi = p["fixed"]
    return {"supplies": supplies, "demands": demands,
            "costs": [[rng.randint(1, 20) for _ in range(n)] for _ in range(m)],
            "fixed": [[rng.randint(lo, hi) for _ in range(n)] for _ in range(m)]}


def describe(p: dict) -> str:
    lo, hi = p["fixed"]
    return (f"Each has {p['sources']} sources and {p['sinks']} sinks. Every demand is an integer drawn uniformly from "
            f"10 to 50; the supplies share the total demand in proportion to weights drawn uniformly from 1 to 2, "
            f"rounded down, the last source taking what rounding leaves. Every cost per unit is an integer drawn "
            f"uniformly from 1 to 20 and every fixed charge one from {lo} to {hi}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # with many more routes (20 sources and 50 sinks) the search stays further from its best
    "m8-n20-f100-300": {"sources": 8, "sinks": 20, "fixed": [100, 300]},
    "m10-n30-f50-150": {"sources": 10, "sinks": 30, "fixed": [50, 150]},
    "m10-n40-f200-600": {"sources": 10, "sinks": 40, "fixed": [200, 600]},
    "m12-n25-f100-300": {"sources": 12, "sinks": 25, "fixed": [100, 300]},
    "m15-n30-f200-600": {"sources": 15, "sinks": 30, "fixed": [200, 600]},
    "m15-n45-f100-300": {"sources": 15, "sinks": 45, "fixed": [100, 300]},
    "m20-n40-f50-150": {"sources": 20, "sinks": 40, "fixed": [50, 150]},
    "m12-n35-f200-600": {"sources": 12, "sinks": 35, "fixed": [200, 600]},
}

FAMILY = Family(
    name="fixed-charge-transport", module="transport", function="ship",
    arguments=(Argument("supplies", "list[int]", "`supplies[i]` is the number of units source i has"),
               Argument("demands", "list[int]", "`demands[j]` is the number of units sink j needs; the demands add up "
                                                "to the supplies"),
               Argument("costs", "list[list[int]]", "`costs[i][j]` is the cost of each unit shipped from source i to "
                                                    "sink j"),
               Argument("fixed", "list[list[int]]", "`fixed[i][j]` is the charge for using the route from source i to "
                                                    "sink j at all")),
    returns="list[list[int]]",
    task="The function decides how many units each source ships to each sink, so that every source ships all its "
         "supply and every sink receives its demand. A route from source i to sink j that carries x > 0 units costs "
         "x * costs[i][j] + fixed[i][j]; a route that carries nothing costs nothing. The lower the total cost over "
         "all routes, the better.",
    answer="a list `amount` with one list per source: `amount[i][j]` is the number of units source i ships to sink j, "
           "an integer.",
    validity=("`amount` has len(supplies) lists of len(demands) integers, each 0 or more;",
              "every row adds up to its supply: sum(amount[i]) == supplies[i];",
              "every column adds up to its demand: the sum over i of amount[i][j] == demands[j]."),
    better="for a lower total cost",
    example="`ship([3, 2], [4, 1], [[1, 5], [2, 1]], [[10, 10], [10, 10]], 0)` could return `[[3, 0], [1, 1]]`: three "
            "routes carry units, costing 3 * 1 + 10, 1 * 2 + 10 and 1 * 1 + 10, 36 in all.",
    sense="min", relative=True, epsilon=0.03, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
