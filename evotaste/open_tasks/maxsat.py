"""Weighted maximum satisfiability: assign truth values to variables so that the satisfied weighted clauses weigh the
most.

Instances are random weighted formulas over-constrained enough that not every clause can be satisfied: each clause has
`lengths` distinct variables drawn at random, each negated with probability one half, and an integer weight drawn
uniformly from 1 to `weight`. Variables are numbered from 1 and literals written as in the DIMACS format (v for
variable v, -v for its negation). No optimum is known; the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the strong
program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, host_call, int_list

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    truth = int_list(answer, "the answer", instance["n"], 0, 1)
    return float(sum(w for clause, w in zip(instance["clauses"], instance["weights"])
                     if any((truth[abs(x) - 1] == 1) == (x > 0) for x in clause)))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, lo, hi = p["n"], *p["lengths"]
    clauses = []
    for _ in range(p["clauses"]):
        variables = rng.sample(range(1, n + 1), rng.randint(lo, hi))
        clauses.append([v if rng.random() < 0.5 else -v for v in variables])
    return {"n": n, "clauses": clauses, "weights": [rng.randint(1, p["weight"]) for _ in clauses]}


def describe(p: dict) -> str:
    lo, hi = p["lengths"]
    length = f"{lo}" if lo == hi else f"from {lo} to {hi} (uniformly)"
    weight = "1" if p["weight"] == 1 else f"an integer drawn uniformly from 1 to {p['weight']}"
    return (f"Each has {p['n']} variables and {p['clauses']} clauses. A clause has {length} distinct variables drawn "
            f"at random, each negated with probability 1/2, and its weight is {weight}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def draw(rng: random.Random) -> dict:
    """A setting for the generated training stream: around the fixed settings and wider (never one of them)."""
    while True:
        lengths, lo, hi = rng.choice([([3, 3], 4, 9), ([2, 4], 3, 6), ([2, 5], 4, 7), ([2, 2], 2.5, 4)])
        n = rng.randint(80, 300)
        p = {"n": n, "clauses": round(n * rng.uniform(lo, hi)), "lengths": lengths, "weight": rng.choice([1, 10, 100])}
        if p not in SETTINGS.values():
            return p


SETTINGS = {
    "n100-m600-k3": {"n": 100, "clauses": 600, "lengths": [3, 3], "weight": 10},
    "n150-m1200-k3": {"n": 150, "clauses": 1200, "lengths": [3, 3], "weight": 10},
    "n200-m1000-k3": {"n": 200, "clauses": 1000, "lengths": [3, 3], "weight": 100},
    "n250-m2000-k3": {"n": 250, "clauses": 2000, "lengths": [3, 3], "weight": 10},
    "n100-m400-k2to4": {"n": 100, "clauses": 400, "lengths": [2, 4], "weight": 10},
    "n200-m1000-k2to5": {"n": 200, "clauses": 1000, "lengths": [2, 5], "weight": 10},
    "n150-m450-k2": {"n": 150, "clauses": 450, "lengths": [2, 2], "weight": 10},
    "n300-m2000-k3": {"n": 300, "clauses": 2000, "lengths": [3, 3], "weight": 1},
}

FAMILY = Family(
    name="max-sat", module="maxsat", function="assign",
    arguments=(Argument("n", "int", "the number of variables, numbered 1 to n"),
               Argument("clauses", "list[list[int]]", "the clauses, each a list of literals: v stands for variable v "
                                                      "and -v for its negation (1 <= v <= n); a clause has no "
                                                      "variable twice"),
               Argument("weights", "list[int]", "the weight of each clause, a positive integer")),
    returns="list[int]",
    task="The function gives every variable a truth value. A clause is satisfied when at least one of its literals "
         "is true (v is true when variable v is true, -v when it is false). The larger the total weight of the "
         "satisfied clauses, the better.",
    answer="a list `truth` of n integers: `truth[v - 1]` is 1 if variable v is true and 0 if it is false.",
    validity=("`truth` is a list of n integers, each 0 or 1 (the integers themselves: True and False are not "
              "accepted).",),
    better="for a larger total weight of satisfied clauses",
    example="`assign(3, [[1, -2], [2, 3], [-1, -3], [-2]], [4, 1, 2, 3], 0)` could return `[1, 1, 0]`: the clauses "
            "[1, -2], [2, 3] and [-1, -3] are satisfied and [-2] is not, so the total weight is 4 + 1 + 2 = 7.",
    sense="max", relative=True, epsilon=0.008, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
