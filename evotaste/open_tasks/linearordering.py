"""Linear ordering: order the rows and columns of a square matrix alike so that the entries above the diagonal sum to
the most.

Instances are random integer matrices with a zero diagonal, entries drawn uniformly from 0 to `high` (when the row
comes before the column in a hidden random order) or from 0 to `low` (when it comes after), as in the random sets of
LOLIB and Mitchell and Borchers' sets; `low` = `high` gives a matrix with no hidden order. No optimum is known; the
reference value is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the
candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    matrix = instance["matrix"]
    n = len(matrix)
    order = index_set(answer, "the answer", n, n)
    return float(sum(matrix[order[a]][order[b]] for a in range(n) for b in range(a + 1, n)))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n = p["n"]
    rank = list(range(n))
    rng.shuffle(rank)  # the hidden order: row i comes rank[i]-th
    matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i][j] = rng.randint(0, p["high"] if rank[i] < rank[j] else p["low"])
    return {"matrix": matrix}


def describe(p: dict) -> str:
    n, high, low = p["n"], p["high"], p["low"]
    entries = (f"an integer drawn uniformly from 0 to {high}" if high == low else
               f"an integer drawn uniformly from 0 to {high} if its row comes before its column in a hidden random "
               f"order of the rows, and from 0 to {low} otherwise")
    return f"Each is a {n} x {n} matrix with zeros on its diagonal; every other entry is {entries}."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def draw(rng: random.Random) -> dict:
    """A setting for the generated training stream: around the fixed settings and wider (never one of them)."""
    while True:
        p = {"n": rng.randint(50, 160), "high": 99, "low": rng.choice([99, rng.randint(30, 90)])}
        if p not in SETTINGS.values():
            return p


# Matrices without zeros: with seven entries in ten 0, best insertion scores 0.52 to 0.64 and the strong program 0.85 to
# 0.99 per instance.
SETTINGS = {
    "uniform-n60": {"n": 60, "high": 99, "low": 99},
    "uniform-n100": {"n": 100, "high": 99, "low": 99},
    "uniform-n150": {"n": 150, "high": 99, "low": 99},
    "hidden-n60-l59": {"n": 60, "high": 99, "low": 59},
    "hidden-n80-l39": {"n": 80, "high": 99, "low": 39},
    "hidden-n100-l79": {"n": 100, "high": 99, "low": 79},
    "hidden-n120-l89": {"n": 120, "high": 99, "low": 89},
    "hidden-n150-l59": {"n": 150, "high": 99, "low": 59},
}

FAMILY = Family(
    name="linear-ordering", module="linearordering", function="order",
    arguments=(Argument("matrix", "list[list[int]]", "a square matrix of non-negative integers, as a list of rows; "
                                                     "its diagonal is 0"),),
    returns="list[int]",
    task="The function puts the rows of a square matrix in an order, and its columns in the same order. The value of "
         "an order is the sum of the entries that end up above the diagonal: the sum of `matrix[order[a]][order[b]]` "
         "over all positions a < b. The larger it is, the better.",
    answer="the list `order` of all row indices: `order[a]` is the row (and column) placed at position a.",
    validity=("the answer is a list of len(matrix) distinct integers, each between 0 and len(matrix) - 1, so that "
              "every row appears once.",),
    better="for a larger value",
    example="`order([[0, 1, 6], [4, 0, 2], [3, 5, 0]], 0)` could return `[2, 0, 1]`: the entries above the diagonal "
            "are then `matrix[2][0]` = 3, `matrix[2][1]` = 5 and `matrix[0][1]` = 1, so the value is 9.",
    sense="max", relative=True, epsilon=0.005, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
