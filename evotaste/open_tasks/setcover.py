"""Weighted set cover: choose sets of given costs that together cover every element, at least total cost.

Instances in the manner of Beasley's OR-Library sets: every set contains every element independently with a given
density (a set left empty gets one random element), elements in fewer than two sets are added to random sets until
each is in two, and costs are uniform integers or all 1. No optimum is known; the reference value is the strong
program's on the host with REFERENCE_EFFORT times its search.
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, chosen, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    n, sets, costs = instance["n"], instance["sets"], instance["costs"]
    chosen = index_set(answer, "the answer", len(sets))
    covered = [False] * n
    for j in chosen:
        for e in sets[j]:
            covered[e] = True
    if not all(covered):
        raise Invalid(f"element {covered.index(False)} is in none of the sets chosen")
    return float(sum(costs[j] for j in chosen))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, k = p["n"], p["sets"]
    sets = [{e for e in range(n) if rng.random() < p["density"]} for _ in range(k)]
    for s in sets:
        if not s:
            s.add(rng.randrange(n))
    count = [0] * n
    for s in sets:
        for e in s:
            count[e] += 1
    for e in range(n):
        while count[e] < 2:
            s = sets[rng.randrange(k)]
            if e not in s:
                s.add(e)
                count[e] += 1
    costs = [rng.randint(1, p["cost"]) for _ in range(k)]
    return {"n": n, "sets": [sorted(s) for s in sets], "costs": costs}


def describe(p: dict) -> str:
    costs = "every set costs 1" if p["cost"] == 1 else f"the costs are integers drawn uniformly from 1 to {p['cost']}"
    return (f"Each has {p['n']} elements and {p['sets']} sets. Every set contains every element independently with "
            f"probability {p['density']:g} (a set left empty gets one random element), elements in fewer than two "
            f"sets are then added to random sets until each is in two, and {costs}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


# Weighted only: unit costs give covers of some 25 sets, a coarse 4% per set, and a trivial gap ten times smaller.
# With 200 elements in 1,000 sets of density 5% the strong program stalls on some instances (two of the census's four).
SETTINGS = {
    "n100-s500-d5-c100": {"n": 100, "sets": 500, "density": 0.05, "cost": 100},
    "n200-s1000-d2-c100": {"n": 200, "sets": 1000, "density": 0.02, "cost": 100},
    "n200-s2000-d2-c1000": {"n": 200, "sets": 2000, "density": 0.02, "cost": 1000},
    "n250-s1250-d4-c100": {"n": 250, "sets": 1250, "density": 0.04, "cost": 100},
    "n300-s1500-d3-c100": {"n": 300, "sets": 1500, "density": 0.03, "cost": 100},
    "n400-s1000-d3-c20": {"n": 400, "sets": 1000, "density": 0.03, "cost": 20},
    "n400-s2000-d2-c100": {"n": 400, "sets": 2000, "density": 0.02, "cost": 100},
    "n500-s1000-d2-c20": {"n": 500, "sets": 1000, "density": 0.02, "cost": 20},
}


def draw(rng: random.Random) -> dict:
    """A setting for the training stream, from ranges around the fixed settings: wider in size and in the continuous
    parameters, on the shapes the notes above keep in the standard program's band."""
    shape = rng.randrange(3)
    if shape == 0:
        return {"n": rng.randint(100, 150), "sets": rng.randint(500, 750), "density": 0.05, "cost": 100}
    if shape == 1:
        return {"n": rng.randint(200, 500), "sets": rng.randint(1000, 2000), "density": 0.02,
                "cost": rng.choice([20, 100, 1000])}
    return {"n": rng.randint(250, 350), "sets": rng.randint(1250, 1750), "density": rng.choice([0.03, 0.04]),
            "cost": 100}

FAMILY = Family(
    name="set-cover", module="setcover", function="cover",
    arguments=(Argument("n", "int", "the number of elements, numbered 0 to n - 1"),
               Argument("sets", "list[list[int]]", "the elements of each set, distinct integers between 0 and n - 1; "
                                                   "every element is in at least one set"),
               Argument("costs", "list[int]", "the cost of each set, a positive integer")),
    returns="list[int]",
    task="The function chooses sets that together cover every element: set j contains the elements `sets[j]` and "
         "costs `costs[j]`. The smaller the total cost of the sets chosen, the better.",
    answer="the list of the indices of the sets chosen, in any order.",
    validity=("the answer is a list of distinct integers, each between 0 and len(sets) - 1;",
              "every element from 0 to n - 1 is in at least one of the sets chosen."),
    better="for a smaller total cost",
    example="`cover(4, [[0, 1], [1, 2, 3], [0, 3], [2]], [3, 4, 2, 1], 0)` could return `[0, 1]`: sets 0 and 1 "
            "together contain the elements 0, 1, 2 and 3, at a cost of 3 + 4 = 7.",
    sense="min", relative=True, epsilon=0.01, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=chosen)
