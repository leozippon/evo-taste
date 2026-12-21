"""Boolean matrix factorisation: write a 0/1 matrix as the Boolean product of two 0/1 matrices of a given inner size,
with as few cells wrong as possible.

Instances in the manner of Miettinen et al.'s synthetic data: two random 0/1 factors with a given density, their
Boolean product, and a share of its cells flipped at random. No optimum is known; the reference value is the strong
program's on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never
worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, int_list, host_call, list_of

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    matrix, rank = instance["matrix"], instance["rank"]
    pair = list_of(answer, "the answer", 2)
    left = [int_list(row, f"the answer[0][{i}]", rank, 0, 1)
            for i, row in enumerate(list_of(pair[0], "the answer[0]", len(matrix)))]
    right = [int_list(row, f"the answer[1][{t}]", len(matrix[0]), 0, 1)
             for t, row in enumerate(list_of(pair[1], "the answer[1]", rank))]
    columns = [[t for t in range(rank) if right[t][j]] for j in range(len(matrix[0]))]
    return float(sum(int(any(a[t] for t in ts)) != m for a, row in zip(left, matrix) for ts, m in zip(columns, row)))


def canonical(answer: list) -> list:
    """The same factors in another order (column t of L with row t of R) give the same product: in sorted order."""
    if not answer:
        return []
    left, right = answer
    order = sorted(range(len(right)), key=lambda t: ([row[t] for row in left], right[t]))
    return [[[row[t] for t in order] for row in left], [right[t] for t in order]]


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    r, c, k, d = p["rows"], p["columns"], p["rank"], p["density"]
    left = [[int(rng.random() < d) for _ in range(k)] for _ in range(r)]
    right = [[int(rng.random() < d) for _ in range(c)] for _ in range(k)]
    matrix = [[int(any(a[t] and right[t][j] for t in range(k))) ^ int(rng.random() < p["noise"]) for j in range(c)]
              for a in left]
    return {"matrix": matrix, "rank": k}


def describe(p: dict) -> str:
    return (f"Each matrix has {p['rows']} rows and {p['columns']} columns, and the rank is {p['rank']}. It is the "
            f"Boolean product of a {p['rows']} x {p['rank']} and a {p['rank']} x {p['columns']} matrix whose entries "
            f"are 1 with probability {p['density']}, each drawn independently, with every cell then flipped with "
            f"probability {p['noise']}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # denser factors or larger noisy matrices leave the greedy further off, sparse ones of high rank nearer
    "r60-c60-k4-d25-n3": {"rows": 60, "columns": 60, "rank": 4, "density": 0.25, "noise": 0.03},
    "r80-c60-k6-d20-n5": {"rows": 80, "columns": 60, "rank": 6, "density": 0.2, "noise": 0.05},
    "r100-c80-k8-d15-n3": {"rows": 100, "columns": 80, "rank": 8, "density": 0.15, "noise": 0.03},
    "r100-c100-k6-d20-n4": {"rows": 100, "columns": 100, "rank": 6, "density": 0.2, "noise": 0.04},
    "r120-c80-k10-d15-n2": {"rows": 120, "columns": 80, "rank": 10, "density": 0.15, "noise": 0.02},
    "r120-c100-k8-d15-n3": {"rows": 120, "columns": 100, "rank": 8, "density": 0.15, "noise": 0.03},
    "r150-c100-k6-d20-n3": {"rows": 150, "columns": 100, "rank": 6, "density": 0.2, "noise": 0.03},
    "r150-c120-k10-d12-n3": {"rows": 150, "columns": 120, "rank": 10, "density": 0.12, "noise": 0.03},
}

FAMILY = Family(
    name="boolean-factorisation", module="factorisation", function="factor",
    arguments=(Argument("matrix", "list[list[int]]", "the matrix to write, a list of rows of equal length, every "
                                                     "entry 0 or 1"),
               Argument("rank", "int", "the inner size of the product")),
    returns="list[list[list[int]]]",
    task="The function finds two 0/1 matrices L (len(matrix) rows of `rank` entries) and R (`rank` rows of "
         "len(matrix[0]) entries) whose Boolean product P is close to `matrix`: P[i][j] is 1 if L[i][t] and R[t][j] "
         "are both 1 for some t, and 0 otherwise. The fewer cells (i, j) where P[i][j] differs from matrix[i][j], the "
         "better.",
    answer="a list `[L, R]` of the two matrices, each a list of rows: `L[i][t]` and `R[t][j]` are 0 or 1.",
    validity=("`L` is a list of len(matrix) lists of `rank` integers, each 0 or 1;",
              "`R` is a list of `rank` lists of len(matrix[0]) integers, each 0 or 1."),
    better="for fewer cells that differ",
    example="`factor([[1, 1, 0], [1, 1, 1], [0, 0, 1]], 2, 0)` could return `[[[1, 0], [1, 1], [0, 1]], [[1, 1, 0], "
            "[0, 0, 1]]]`: row 1 of L uses both rows of R, so P is [[1, 1, 0], [1, 1, 1], [0, 0, 1]] and no cell "
            "differs.",
    sense="min", relative=True, epsilon=0.25, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
