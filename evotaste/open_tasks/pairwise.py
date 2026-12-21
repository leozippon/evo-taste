"""Pairwise coverage: choose a fixed number of test rows, each giving every factor one of its levels, so that the
weighted pairs of factor levels they leave uncovered weigh as little as possible (combinatorial interaction testing,
with too few rows for a covering array and weights on the pairs).

Instances have factors of mixed numbers of levels and a random share of the pairs of levels of two factors, each with
an integer weight. Each row covers one pair of levels of every two factors, so with too few rows the rows have to share
out the pairs worth most. An integer program needs a variable per row and pair and is far too large. No optimum is
known; the reference value is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds
extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, int_list, list_of

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    levels, size = instance["levels"], instance["size"]
    rows = list_of(answer, "the answer", size)
    seen = set()
    for r, row in enumerate(rows):
        int_list(row, f"row {r}", len(levels), 0)
        for i, (x, v) in enumerate(zip(row, levels)):
            if x >= v:
                raise Invalid(f"row {r} gives factor {i} level {x}, but it has {v} levels")
        seen.update((i, row[i], j, row[j]) for i in range(len(levels)) for j in range(i + 1, len(levels)))
    return float(sum(w for i, a, j, b, w in instance["interactions"] if (i, a, j, b) not in seen))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    k = p["k"]
    levels = [rng.randint(p["low"], p["high"]) for _ in range(k)]
    interactions = [[i, a, j, b, rng.randint(1, p["weight"])]
                    for i in range(k) for j in range(i + 1, k) for a in range(levels[i]) for b in range(levels[j])
                    if rng.random() < p["share"]]
    return {"levels": levels, "size": p["size"], "interactions": interactions}


def describe(p: dict) -> str:
    return (f"Each instance has {p['k']} factors, each with a number of levels drawn uniformly from {p['low']} to "
            f"{p['high']}, and asks for {p['size']} rows. Each pair of levels of two factors is an interaction with "
            f"probability {p['share']}, of weight drawn uniformly from the integers 1 to {p['weight']}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def canonical(answer: list) -> list:
    return sorted(answer)


SETTINGS = {  # with more factors the strong program's search falls behind its longer run
    "k10-l4-7-s30": {"k": 10, "low": 4, "high": 7, "size": 30, "share": 0.8, "weight": 100},
    "k12-l3-6-s18": {"k": 12, "low": 3, "high": 6, "size": 18, "share": 0.8, "weight": 10},
    "k15-l2-6-s14": {"k": 15, "low": 2, "high": 6, "size": 14, "share": 0.7, "weight": 100},
    "k20-l2-4-s12": {"k": 20, "low": 2, "high": 4, "size": 12, "share": 0.8, "weight": 10},
    "k25-l2-5-s15": {"k": 25, "low": 2, "high": 5, "size": 15, "share": 0.8, "weight": 10},
    "k30-l3-5-s16": {"k": 30, "low": 3, "high": 5, "size": 16, "share": 0.6, "weight": 100},
    "k35-l2-4-s10": {"k": 35, "low": 2, "high": 4, "size": 10, "share": 0.6, "weight": 100},
    "k40-l2-3-s8": {"k": 40, "low": 2, "high": 3, "size": 8, "share": 0.9, "weight": 10},
}

FAMILY = Family(
    name="pairwise-coverage", module="pairwise", function="design",
    arguments=(Argument("levels", "list[int]", "the number of levels of each factor, at least 2; factor i takes "
                                               "levels 0 to levels[i] - 1"),
               Argument("size", "int", "the number of rows to return"),
               Argument("interactions", "list[list[int]]", "the interactions, each [i, a, j, b, w] with i < j: "
                                                           "factor i at level a together with factor j at level b, "
                                                           "of weight w, a positive integer; no two name the same "
                                                           "levels")),
    returns="list[list[int]]",
    task="The function chooses rows, each giving every factor one of its levels. An interaction is covered when some "
         "row gives factor i level a and factor j level b. The smaller the total weight of the interactions that no "
         "row covers, the better.",
    answer="a list of `size` rows, each a list of `len(levels)` levels, the level of factor i at index i.",
    validity=("the answer is a list of `size` lists, each of `len(levels)` integers;",
              "the integer at index i of each row is between 0 and levels[i] - 1."),
    better="for a smaller uncovered weight",
    example="with `levels = [2, 2, 3]`, `size = 2` and `interactions = [[0, 0, 1, 0, 3], [0, 1, 1, 1, 2], [1, 0, 2, "
            "2, 4], [0, 0, 2, 1, 1]]`, `design(levels, 2, interactions, 0)` could return `[[0, 0, 1], [1, 1, 2]]`, "
            "which leaves only `[1, 0, 2, 2, 4]` uncovered, of weight 4. `[[0, 0, 2], [1, 1, 0]]` leaves only `[0, "
            "0, 2, 1, 1]`, of weight 1. `[[0, 0, 2], [1, 1, 3]]` is not valid: factor 2 has no level 3.",
    sense="min", relative=True, epsilon=0.15, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
