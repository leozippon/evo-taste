"""Three-index assignment: match n items of each of three kinds into n triples, one item of each kind in every triple,
at the least total cost, a triple costing what its three pairs cost together.

Instances are decomposable in the manner of Crama and Spieksma's, which keeps the problem hard: three matrices of pair
costs drawn uniformly. Three sets of points with distances as costs were left out: there the strong program's search
settles at once, and its longer run finds nothing better. No optimum is known; the reference value is the strong
program's on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never
worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, int_list, list_of

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    ab, ac, bc = instance["ab"], instance["ac"], instance["bc"]
    n = len(ab)
    triples = [int_list(t, f"the answer[{x}]", 3, 0, n - 1) for x, t in enumerate(list_of(answer, "the answer", n))]
    for place, kind in enumerate(("first", "second", "third")):
        seen = set()
        for i, t in enumerate(triples):
            if t[place] in seen:
                raise Invalid(f"index {t[place]} is the {kind} entry of more than one triple (again in answer[{i}])")
            seen.add(t[place])
    return float(sum(ab[i][j] + ac[i][k] + bc[j][k] for i, j, k in triples))


def canonical(answer: list) -> list:
    """The triples in any order are one assignment: the triples sorted."""
    return sorted(answer)


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n = p["n"]
    return {key: [[rng.randint(0, p["high"]) for _ in range(n)] for _ in range(n)] for key in ("ab", "ac", "bc")}


def describe(p: dict) -> str:
    return f"Each has n = {p['n']}; every pair cost is drawn uniformly from the integers 0 to {p['high']}."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # beyond n = 120, sorting the n^3 triples takes a large share of the time limit
    "n30-h100": {"n": 30, "high": 100},
    "n40-h1000": {"n": 40, "high": 1000},
    "n50-h100": {"n": 50, "high": 100},
    "n60-h1000": {"n": 60, "high": 1000},
    "n80-h100": {"n": 80, "high": 100},
    "n90-h1000": {"n": 90, "high": 1000},
    "n110-h100": {"n": 110, "high": 100},
    "n120-h1000": {"n": 120, "high": 1000},
}

FAMILY = Family(
    name="three-index-assignment", module="triples", function="match",
    arguments=(Argument("ab", "list[list[int]]", "an n x n matrix: `ab[i][j]` is what item i of the first kind and "
                                                 "item j of the second cost together"),
               Argument("ac", "list[list[int]]", "an n x n matrix: `ac[i][k]` is what item i of the first kind and "
                                                 "item k of the third cost together"),
               Argument("bc", "list[list[int]]", "an n x n matrix: `bc[j][k]` is what item j of the second kind and "
                                                 "item k of the third cost together")),
    returns="list[list[int]]",
    task="There are n items of each of three kinds, numbered 0 to n - 1 in each kind. The function forms n triples "
         "[i, j, k], each of item i of the first kind, item j of the second and item k of the third, so that every "
         "item is in one triple. A triple costs ab[i][j] + ac[i][k] + bc[j][k]. The smaller the total cost of the "
         "triples, the better.",
    answer="a list of n triples, each a list [i, j, k] of three integers, in any order.",
    validity=("the answer is a list of n lists of three integers, each between 0 and n - 1;",
              "every index from 0 to n - 1 is the first entry of one triple, the second entry of one triple and the "
              "third entry of one triple."),
    better="for a smaller total cost",
    example="with n = 2, `ab = [[1, 5], [5, 1]]`, `ac = [[0, 3], [3, 0]]` and `bc = [[2, 0], [0, 2]]`, "
            "`match(ab, ac, bc, 0)` could return `[[0, 1, 0], [1, 0, 1]]`, costing (5 + 0 + 0) + (5 + 0 + 0) = 10; "
            "`[[0, 0, 0], [1, 1, 1]]` would cost (1 + 0 + 2) + (1 + 0 + 2) = 6. `[[0, 0, 0], [1, 0, 1]]` would put "
            "item 0 of the second kind in two triples.",
    sense="min", relative=True, epsilon=0.08, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
