"""Bin packing: pack items of integer sizes into the fewest bins of a given capacity.

Instances are planted: `bins` bins, each filled to its capacity less a random shortfall of at most `slack` (all
shortfalls together less than one capacity), are cut at random points into pieces whose sizes lie in [lo, hi] (the
piece count cycles through `pieces`), and the pieces are shuffled. The sizes add up to more than `bins` - 1 capacities,
so the planted packing is optimal and the reference value is `bins`. Without slack every bin of an optimal packing is
exactly full, an exact partition that no heuristic tried here completes (the strong program stays one bin over even
with twenty times its search); with about 1% of slack per bin the strong program finds the optimum while first fit
decreasing stays one or two bins over.
"""

from __future__ import annotations

import collections
import random

from evotaste.open_tasks.core import Argument, Family, Invalid, groups, int_list


def value(instance: dict, answer) -> float:
    sizes, capacity = instance["sizes"], instance["capacity"]
    n = len(sizes)
    bins = int_list(answer, "the answer", n, 0, n - 1)
    load = collections.Counter()
    for b, s in zip(bins, sizes):
        load[b] += s
    for b, total in load.items():
        if total > capacity:
            raise Invalid(f"bin {b} holds {total}, more than the capacity {capacity}")
    return float(len(load))


def cut(rng: random.Random, capacity: int, pieces: int, lo: int, hi: int) -> list[int]:
    """The capacity cut at pieces - 1 distinct random points, redrawn until every piece is in [lo, hi]."""
    while True:
        points = sorted(rng.sample(range(1, capacity), pieces - 1))
        sizes = [b - a for a, b in zip([0, *points], [*points, capacity])]
        if all(lo <= s <= hi for s in sizes):
            return sizes


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    while True:  # each planted bin is short of full by at most `slack`, and all of them together by less than a bin
        short = [rng.randint(0, p["slack"]) for _ in range(p["bins"])]
        if sum(short) < p["capacity"]:
            break
    lo, hi = p["pieces"]
    sizes = []
    for b in range(p["bins"]):
        sizes += cut(rng, p["capacity"] - short[b], lo + b % (hi - lo + 1), p["lo"], p["hi"])
    rng.shuffle(sizes)
    return {"sizes": sizes, "capacity": p["capacity"], "optimum": p["bins"]}


def items(p: dict) -> int:
    lo, hi = p["pieces"]
    return sum(lo + b % (hi - lo + 1) for b in range(p["bins"]))


def describe(p: dict) -> str:
    return (f"Each has {items(p)} items with integer sizes between {p['lo']} and {p['hi']}, drawn at random, and bins "
            f"of capacity {p['capacity']}.")


def reference(instance: dict, seed: int) -> float:
    return float(instance["optimum"])


# First fit decreasing is one or two bins over the optimum on these; with less slack or other shapes it is optimal or
# far off (pieces between a fifth and three fifths of the capacity in threes: three bins over).
SETTINGS = {
    "n90-100to700": {"capacity": 1000, "bins": 30, "pieces": [2, 4], "lo": 100, "hi": 700, "slack": 20},
    "n119-150to650": {"capacity": 1000, "bins": 40, "pieces": [2, 4], "lo": 150, "hi": 650, "slack": 20},
    "n149-100to700": {"capacity": 1000, "bins": 50, "pieces": [2, 4], "lo": 100, "hi": 700, "slack": 10},
    "n159-100to500": {"capacity": 1000, "bins": 40, "pieces": [3, 5], "lo": 100, "hi": 500, "slack": 15},
    "n175-150to450": {"capacity": 1000, "bins": 50, "pieces": [3, 4], "lo": 150, "hi": 450, "slack": 10},
    "n199-100to500": {"capacity": 1000, "bins": 50, "pieces": [3, 5], "lo": 100, "hi": 500, "slack": 10},
    "n199-800to3500": {"capacity": 10000, "bins": 40, "pieces": [4, 6], "lo": 800, "hi": 3500, "slack": 100},
    "n319-100to500": {"capacity": 1000, "bins": 80, "pieces": [3, 5], "lo": 100, "hi": 500, "slack": 10},
}


def draw(rng: random.Random) -> dict:
    """A setting for the training stream, from ranges around the fixed settings: wider in size and in the continuous
    parameters, on the shapes the notes above keep in the standard program's band."""
    shape = rng.randrange(4)
    if shape == 0:
        return {"capacity": 1000, "bins": rng.randint(30, 60), "pieces": [2, 4], "lo": rng.randint(100, 150),
                "hi": rng.randint(650, 700), "slack": rng.randint(10, 20)}
    if shape == 1:
        return {"capacity": 1000, "bins": rng.randint(40, 80), "pieces": [3, 5], "lo": 100, "hi": 500,
                "slack": rng.randint(10, 15)}
    if shape == 2:
        return {"capacity": 1000, "bins": rng.randint(40, 60), "pieces": [3, 4], "lo": 150, "hi": 450,
                "slack": rng.randint(8, 12)}
    return {"capacity": 10000, "bins": rng.randint(30, 50), "pieces": [4, 6], "lo": 800, "hi": 3500,
            "slack": rng.randint(80, 120)}

FAMILY = Family(
    name="bin-packing", module="binpacking", function="pack",
    arguments=(Argument("sizes", "list[int]", "the sizes of the items, positive integers"),
               Argument("capacity", "int", "the capacity of every bin, at least the largest size")),
    returns="list[int]",
    task="The function packs items into bins: item i has size `sizes[i]`, and every bin has capacity `capacity`. "
         "The fewer bins it uses, the better.",
    answer="a list `bins` with one entry per item: `bins[i]` is the number of the bin that item i goes into. Bin "
           "numbers are integers from 0 to len(sizes) - 1, and the number of bins used is the number of distinct "
           "bin numbers.",
    validity=("`bins` is a list of len(sizes) integers, each between 0 and len(sizes) - 1;",
              "the sizes of the items in each bin add up to at most `capacity`."),
    better="for fewer bins",
    example="`pack([5, 7, 3, 2, 4], 10, 0)` could return `[0, 1, 0, 1, 2]`: bin 0 holds items 0 and 2 (sizes 5 + 3 = "
            "8), bin 1 holds items 1 and 3 (7 + 2 = 9) and bin 2 holds item 4, so 3 bins are used.",
    sense="min", relative=True, epsilon=0.015, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=groups)
