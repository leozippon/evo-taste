"""Multi-dimensional 0-1 knapsack: choose items of given values and integer weights in several dimensions, within every
capacity, of the greatest total value.

Instances as in Chu and Beasley's OR-Library set: weights uniform in 1..1000, each capacity a share `tightness` of the
weights' total in its dimension, and values correlated with the weights (an item's mean weight plus a random integer
in 0..500). No optimum is known; the reference value is the strong program's on the host with REFERENCE_EFFORT times
its search (its rounds extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, chosen, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    values, weights, capacities = instance["values"], instance["weights"], instance["capacities"]
    chosen = index_set(answer, "the answer", len(values))
    for i, cap in enumerate(capacities):
        total = sum(weights[j][i] for j in chosen)
        if total > cap:
            raise Invalid(f"the items taken weigh {total} in dimension {i}, more than its capacity {cap}")
    return float(sum(values[j] for j in chosen))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, d = p["items"], p["dimensions"]
    weights = [[rng.randint(1, 1000) for _ in range(d)] for _ in range(n)]
    capacities = [int(p["tightness"] * sum(w[i] for w in weights)) for i in range(d)]
    values = [sum(w) // d + rng.randint(0, 500) for w in weights]
    return {"values": values, "weights": weights, "capacities": capacities}


def describe(p: dict) -> str:
    return (f"Each has {p['items']} items and {p['dimensions']} dimensions. The weights are integers drawn uniformly "
            f"from 1 to 1000; each capacity is {p['tightness']:g} times the total weight of all items in its "
            f"dimension, rounded down; an item's value is its mean weight, rounded down, plus an integer drawn "
            f"uniformly from 0 to 500.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # with 100 items the efficiency greedy is up to 11% below the linear bound, too far for one score map
    "n250-d10-t25": {"items": 250, "dimensions": 10, "tightness": 0.25},
    "n250-d10-t50": {"items": 250, "dimensions": 10, "tightness": 0.5},
    "n250-d30-t50": {"items": 250, "dimensions": 30, "tightness": 0.5},
    "n400-d10-t25": {"items": 400, "dimensions": 10, "tightness": 0.25},
    "n500-d5-t25": {"items": 500, "dimensions": 5, "tightness": 0.25},
    "n500-d10-t50": {"items": 500, "dimensions": 10, "tightness": 0.5},
    "n500-d10-t25": {"items": 500, "dimensions": 10, "tightness": 0.25},
    "n500-d30-t25": {"items": 500, "dimensions": 30, "tightness": 0.25},
}

FAMILY = Family(
    name="knapsack", module="knapsack", function="choose",
    arguments=(Argument("values", "list[int]", "the values of the items, positive integers"),
               Argument("weights", "list[list[int]]", "`weights[j][i]` is the weight of item j in dimension i, a "
                                                      "positive integer"),
               Argument("capacities", "list[int]", "the capacity of each dimension")),
    returns="list[int]",
    task="The function chooses items to take. Item j has value `values[j]` and, in each dimension i, weight "
         "`weights[j][i]`; the items taken may weigh at most `capacities[i]` in every dimension i. The larger the "
         "total value of the items taken, the better.",
    answer="the list of the indices of the items taken, in any order.",
    validity=("the answer is a list of distinct integers, each between 0 and len(values) - 1;",
              "in every dimension i, the weights `weights[j][i]` of the items taken add up to at most "
              "`capacities[i]`."),
    better="for a larger total value",
    example="`choose([10, 7, 8], [[3, 5], [4, 1], [2, 4]], [6, 6], 0)` could return `[1, 2]`: items 1 and 2 weigh 4 + "
            "2 = 6 in dimension 0 and 1 + 4 = 5 in dimension 1, within the capacities, and are worth 7 + 8 = 15.",
    sense="max", relative=True, epsilon=0.015, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=chosen)
