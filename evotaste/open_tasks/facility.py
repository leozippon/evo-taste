"""Uncapacitated facility location: open facilities of given costs and assign every customer to an open one, at least
opening plus assignment cost.

Instances are Euclidean, unlike p-median's on two point sets: facilities and customers at random points of a square, a
customer's cost from a facility its distance times its demand, and opening costs drawn from a range of the setting's,
so that how many facilities to open is part of the problem. Random assignment costs as in Koerkel and Ghosh's sets were
left out (greedy opening is within 1% of the reference there), and so were costs that make each customer cheap from a
few random facilities only (the strong program stays 2 to 4% above its own longer run). No optimum is known; the
reference value is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the
candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import math
import random

from evotaste.open_tasks.core import Argument, Family, host_call, int_list

REFERENCE_EFFORT = 8
SIDE = 1000


def value(instance: dict, answer) -> float:
    opening, costs = instance["opening"], instance["costs"]
    facility = int_list(answer, "the answer", len(costs[0]), 0, len(opening) - 1)
    return float(sum(opening[i] for i in set(facility)) + sum(costs[i][j] for j, i in enumerate(facility)))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    m, n = p["facilities"], p["customers"]
    lo, hi = p["opening"]
    opening = [rng.randint(lo, hi) for _ in range(m)]
    fac = [(rng.random() * SIDE, rng.random() * SIDE) for _ in range(m)]
    cus = [(rng.random() * SIDE, rng.random() * SIDE) for _ in range(n)]
    demand = [rng.randint(1, 10) for _ in range(n)]
    return {"opening": opening, "costs": [[round(demand[j] * math.dist(f, c)) for j, c in enumerate(cus)] for f in fac]}


def describe(p: dict) -> str:
    m, n = p["facilities"], p["customers"]
    lo, hi = p["opening"]
    return (f"Each has {m} facilities and {n} customers at points drawn uniformly in a {SIDE} x {SIDE} square; every "
            f"customer has a demand, an integer drawn uniformly from 1 to 10, and serving a customer from a facility "
            f"costs its demand times their distance, rounded to an integer; each facility's opening cost is an integer "
            f"drawn uniformly from {lo} to {hi}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


# Opening costs around 4,000 to 10,000 and at most two customers per facility: with three to five customers per
# facility greedy opening scores 0.72 to 0.88, by the instance, with cheaper facilities (around 2,000) about 0.77, with
# dearer ones (around 20,000) about 0.63.
SETTINGS = {
    "m60-n120-f5k": {"facilities": 60, "customers": 120, "opening": [2500, 7500]},
    "m70-n140-f8k": {"facilities": 70, "customers": 140, "opening": [4000, 12000]},
    "m80-n160-f6k": {"facilities": 80, "customers": 160, "opening": [3000, 9000]},
    "m100-n200-f7k": {"facilities": 100, "customers": 200, "opening": [3500, 10500]},
    "m120-n120-f5k": {"facilities": 120, "customers": 120, "opening": [2500, 7500]},
    "m120-n120-f10k": {"facilities": 120, "customers": 120, "opening": [5000, 15000]},
    "m120-n240-f10k": {"facilities": 120, "customers": 240, "opening": [5000, 15000]},
    "m150-n180-f4k": {"facilities": 150, "customers": 180, "opening": [2000, 6000]},
}


def draw(rng: random.Random) -> dict:
    """A setting from the family's ranges (sizes around the fixed settings' and wider), never one of the fixed
    settings."""
    while True:
        f, m = rng.randrange(4000, 10001, 1000), rng.randrange(50, 161, 10)
        p = {"facilities": m, "customers": rng.randrange(100, min(260, 2 * m) + 1, 10), "opening": [f // 2, f * 3 // 2]}
        if p not in SETTINGS.values():
            return p


FAMILY = Family(
    name="facility-location", module="facility", function="serve",
    arguments=(Argument("opening", "list[int]", "`opening[i]` is the cost of opening facility i, a positive integer"),
               Argument("costs", "list[list[int]]", "`costs[i][j]` is the cost of serving customer j from facility i, "
                                                    "a non-negative integer")),
    returns="list[int]",
    task="The function chooses, for every customer, the facility that serves it; the facilities that serve at least "
         "one customer are open. The cost is the total opening cost of the open facilities plus, for every customer, "
         "the cost of serving it from its facility; the smaller it is, the better.",
    answer="a list `facility` with one entry per customer: `facility[j]` is the facility, an integer from 0 to "
           "len(opening) - 1, that serves customer j.",
    validity=("`facility` is a list of len(costs[0]) integers, each between 0 and len(opening) - 1.",),
    better="for a smaller cost",
    example="`serve([10, 4, 7], [[1, 9, 8, 2], [6, 3, 2, 9], [5, 5, 1, 4]], 0)` could return `[0, 1, 1, 0]`: "
            "facilities 0 and 1 are open (10 + 4), facility 0 serves customers 0 and 3 (1 + 2) and facility 1 "
            "serves customers 1 and 2 (3 + 2), so the cost is 14 + 3 + 5 = 22.",
    sense="min", relative=True, epsilon=0.0013, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
