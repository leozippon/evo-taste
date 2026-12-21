"""Boolean matrix factorisation: write a 0/1 matrix as the Boolean product of two 0/1 matrices of a given inner size,
with as few cells wrong as possible.

Instances in the manner of Miettinen et al.'s synthetic data: two random 0/1 factors with a given density, their
Boolean product, and a share of its cells flipped at random. The ranks are 14 to 16 and the noise 10 to 12%: with a
lower rank or less noise the strong program recovers the planted factors, every good program then reaches the same top,
and alternating between the two factors, each row's best choice found by trying all 2^rank subsets, reaches it within
the time limit up to rank 12. With 15% noise, or a density of 10% at rank 15 or 16, the all-0 answer comes so close to
the planted factors' error that the strong program falls below 0.9. No optimum is known; the reference value is the
best known, the smaller of the planted factors' error (the cells flipped, kept in the instance for the scorer) and the
strong program's value on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so
it is never worse than the strong program itself). The planted factors are the better of the two on most instances, by
up to a tenth.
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
    flips = [[int(rng.random() < p["noise"]) for _ in range(c)] for _ in range(r)]
    matrix = [[int(any(a[t] and right[t][j] for t in range(k))) ^ f for j, f in enumerate(row)]
              for a, row in zip(left, flips)]
    return {"matrix": matrix, "rank": k, "planted": sum(map(sum, flips))}  # the planted factors' error


def describe(p: dict) -> str:
    return (f"Each matrix has {p['rows']} rows and {p['columns']} columns, and the rank is {p['rank']}. It is the "
            f"Boolean product of a {p['rows']} x {p['rank']} and a {p['rank']} x {p['columns']} matrix whose entries "
            f"are 1 with probability {p['density']}, each drawn independently, with every cell then flipped with "
            f"probability {p['noise']}.")


def reference(instance: dict, seed: int) -> float:
    return min(float(instance["planted"]),
               value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT)))


SETTINGS = {
    "r100-c80-k14-d15-n12": {"rows": 100, "columns": 80, "rank": 14, "density": 0.15, "noise": 0.12},
    "r120-c100-k14-d12-n10": {"rows": 120, "columns": 100, "rank": 14, "density": 0.12, "noise": 0.10},
    "r150-c120-k14-d10-n10": {"rows": 150, "columns": 120, "rank": 14, "density": 0.10, "noise": 0.10},
    "r100-c100-k15-d15-n12": {"rows": 100, "columns": 100, "rank": 15, "density": 0.15, "noise": 0.12},
    "r120-c100-k15-d12-n10": {"rows": 120, "columns": 100, "rank": 15, "density": 0.12, "noise": 0.10},
    "r150-c120-k15-d12-n10": {"rows": 150, "columns": 120, "rank": 15, "density": 0.12, "noise": 0.10},
    "r120-c120-k16-d12-n10": {"rows": 120, "columns": 120, "rank": 16, "density": 0.12, "noise": 0.10},
    "r150-c150-k16-d12-n10": {"rows": 150, "columns": 150, "rank": 16, "density": 0.12, "noise": 0.10},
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
    validity=("`L` is a list of len(matrix) lists of `rank` integers (not True or False), each 0 or 1;",
              "`R` is a list of `rank` lists of len(matrix[0]) integers (not True or False), each 0 or 1."),
    better="for fewer cells that differ",
    example="`factor([[1, 1, 0], [1, 1, 1], [0, 0, 1]], 2, 0)` could return `[[[1, 0], [1, 1], [0, 1]], [[1, 1, 0], "
            "[0, 0, 1]]]`: row 1 of L uses both rows of R, so P is [[1, 1, 0], [1, 1, 1], [0, 0, 1]] and no cell "
            "differs.",
    sense="min", relative=True, epsilon=3.0, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
