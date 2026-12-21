"""Latin square completion: fill as many empty cells of a partial Latin square as possible, so that no symbol repeats
in a row or a column.

Instances are quasigroups with holes in the manner of Achlioptas, Gomes, Kautz and Selman's: a random Latin square
(a cyclic one with its rows, columns and symbols permuted at random) with a share of its cells emptied at random, near
the share where completing them is hardest. Since the hidden square completes the grid, the optimum is known: every
cell filled; the reference value is the number of cells.
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, int_list, list_of


def value(instance: dict, answer) -> float:
    grid = instance["grid"]
    n = len(grid)
    rows = [int_list(row, f"the answer[{r}]", n, -1, n - 1) for r, row in enumerate(list_of(answer, "the answer", n))]
    for r in range(n):
        for c in range(n):
            if grid[r][c] >= 0 and rows[r][c] != grid[r][c]:
                raise Invalid(f"cell ({r}, {c}) holds {rows[r][c]}, not the given symbol {grid[r][c]}")
    for k in range(n):
        for line, cells in ((f"row {k}", rows[k]), (f"column {k}", [rows[r][k] for r in range(n)])):
            symbols = [s for s in cells if s >= 0]
            if len(set(symbols)) != len(symbols):
                twice = next(s for s in symbols if symbols.count(s) > 1)
                raise Invalid(f"symbol {twice} appears twice in {line}")
    return float(sum(s >= 0 for row in rows for s in row))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n = p["n"]
    rows, columns, symbols = (rng.sample(range(n), n) for _ in range(3))
    square = [[symbols[(rows[r] + columns[c]) % n] for c in range(n)] for r in range(n)]
    for r, c in rng.sample([(r, c) for r in range(n) for c in range(n)], round(p["holes"] * n * n)):
        square[r][c] = -1
    return {"grid": square}


def describe(p: dict) -> str:
    return (f"Each grid is {p['n']} x {p['n']}: a Latin square of the symbols 0 to {p['n'] - 1} (the cyclic square, "
            f"symbol (r + c) mod {p['n']} in cell (r, c), with its rows, columns and symbols permuted uniformly at "
            f"random), with {round(p['holes'] * p['n'] ** 2)} cells, drawn uniformly, emptied. Every grid can be "
            f"filled completely.")


def reference(instance: dict, seed: int) -> float:
    return float(len(instance["grid"]) ** 2)


SETTINGS = {
    "n15-h42": {"n": 15, "holes": 0.42},
    "n20-h40": {"n": 20, "holes": 0.40},
    "n20-h45": {"n": 20, "holes": 0.45},
    "n25-h42": {"n": 25, "holes": 0.42},
    "n30-h40": {"n": 30, "holes": 0.40},
    "n30-h45": {"n": 30, "holes": 0.45},
    "n35-h42": {"n": 35, "holes": 0.42},
    "n40-h42": {"n": 40, "holes": 0.42},
}

FAMILY = Family(
    name="latin-square-completion", module="latin", function="fill",
    arguments=(Argument("grid", "list[list[int]]", "an n x n grid, a list of n rows: `grid[r][c]` is the symbol given "
                                                   "in cell (r, c), from 0 to n - 1, or -1 if the cell is empty"),),
    returns="list[list[int]]",
    task="The function fills empty cells of the grid with symbols 0 to n - 1, keeping the given symbols, so that no "
         "symbol appears twice in a row or twice in a column. Cells may be left empty. The more cells hold a symbol, "
         "given or filled, the better.",
    answer="the grid filled: a list of n rows of n integers, each a symbol from 0 to n - 1 or -1 for a cell left "
           "empty.",
    validity=("the answer is a list of n lists of n integers, each between -1 and n - 1;",
              "every cell given a symbol in `grid` holds that symbol;",
              "no symbol appears twice in a row or twice in a column."),
    better="for more cells holding a symbol",
    example="`fill([[0, -1], [-1, -1]], 0)` could return `[[0, 1], [1, 0]]`, all 4 cells holding a symbol. "
            "`[[0, -1], [-1, 0]]` would hold 2; `[[0, 0], [1, -1]]` would repeat 0 in row 0.",
    sense="max", relative=True, epsilon=0.05, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
