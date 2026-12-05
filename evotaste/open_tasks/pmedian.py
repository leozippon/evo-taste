"""p-median: choose p of given points as centres so that the total Euclidean distance from every point to its nearest
centre is least.

Instances are points with integer coordinates in a 10,000 square, uniform or grouped around random cluster centres. No
optimum is known; the reference value is the strong program's on the host with REFERENCE_EFFORT times its search.
"""

from __future__ import annotations

import math
import random

from evotaste.open_tasks.core import Argument, Family, host_call, index_set

REFERENCE_EFFORT = 8
SIDE = 10000


def value(instance: dict, answer) -> float:
    points, p = instance["points"], instance["p"]
    chosen = [points[c] for c in index_set(answer, "the answer", len(points), p)]
    return sum(min(math.hypot(x - cx, y - cy) for cx, cy in chosen) for x, y in points)


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, clusters = p["n"], p["clusters"]
    centres = [(rng.uniform(0, SIDE), rng.uniform(0, SIDE)) for _ in range(clusters)]
    points = []
    for i in range(n):
        if i < p["uniform"] * n:
            points.append([rng.randrange(SIDE), rng.randrange(SIDE)])
        else:
            cx, cy = rng.choice(centres)
            points.append([min(SIDE - 1, max(0, round(rng.gauss(cx, p["spread"])))),
                           min(SIDE - 1, max(0, round(rng.gauss(cy, p["spread"]))))])
    rng.shuffle(points)
    return {"points": points, "p": p["p"]}


def describe(p: dict) -> str:
    n, share = p["n"], p["uniform"]
    uniform = "drawn uniformly from 0 to 9999"
    grouped = (f"drawn around {p['clusters']} cluster centres placed uniformly at random in the square (each point "
               f"from a normal distribution with standard deviation {p['spread']} around a random one of them, rounded "
               f"and clipped to 0..9999)")
    points = (uniform if share == 1 else grouped if share == 0 else
              f"for {round(share * n)} of them {uniform}, for the others {grouped}")
    return f"Each has {n} points whose integer coordinates are {points}, in random order, and p = {p['p']}."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "uniform-n100-p5": {"n": 100, "p": 5, "uniform": 1, "clusters": 1, "spread": 0},
    "uniform-n200-p10": {"n": 200, "p": 10, "uniform": 1, "clusters": 1, "spread": 0},
    "uniform-n300-p50": {"n": 300, "p": 50, "uniform": 1, "clusters": 1, "spread": 0},
    "uniform-n400-p20": {"n": 400, "p": 20, "uniform": 1, "clusters": 1, "spread": 0},
    "clustered-n200-p20": {"n": 200, "p": 20, "uniform": 0, "clusters": 8, "spread": 600},
    "clustered-n300-p5": {"n": 300, "p": 5, "uniform": 0, "clusters": 10, "spread": 800},
    "clustered-n400-p40": {"n": 400, "p": 40, "uniform": 0, "clusters": 20, "spread": 400},
    "mixed-n400-p15": {"n": 400, "p": 15, "uniform": 0.5, "clusters": 10, "spread": 500},
}


def draw(rng: random.Random) -> dict:
    """A setting for the training stream, from ranges around the fixed settings: wider in size and in the continuous
    parameters, on the shapes the notes above keep in the standard program's band."""
    shape = rng.randrange(3)
    if shape == 0:
        n = rng.randint(100, 400)
        return {"n": n, "p": rng.randint(5, min(50, n // 6)), "uniform": 1, "clusters": 1, "spread": 0}
    if shape == 1:
        return {"n": rng.randint(200, 400), "p": rng.randint(5, 40), "uniform": 0, "clusters": rng.randint(8, 20),
                "spread": rng.randint(400, 800)}
    return {"n": rng.randint(300, 400), "p": rng.randint(10, 25), "uniform": 0.5, "clusters": rng.randint(8, 12),
            "spread": rng.randint(400, 600)}

FAMILY = Family(
    name="p-median", module="pmedian", function="centres",
    arguments=(Argument("points", "list[list[int]]", "the points, each as [x, y] with integer coordinates"),
               Argument("p", "int", "the number of centres to choose")),
    returns="list[int]",
    task="The function chooses p of the given points as centres. The cost is the sum, over all points, of the "
         "Euclidean distance from the point to its nearest centre (a centre is at distance 0 from itself); the "
         "smaller the cost, the better.",
    answer="the list of the indices of the p points chosen as centres, in any order.",
    validity=("the answer is a list of p distinct integers, each between 0 and len(points) - 1.",),
    better="for a smaller cost",
    example="`centres([[0, 0], [1, 0], [10, 0], [11, 1]], 2, 0)` could return `[0, 2]`: points 0 and 1 are nearest to "
            "centre 0 (distances 0 and 1) and points 2 and 3 to centre 2 (distances 0 and about 1.414), so the cost is "
            "about 2.414.",
    sense="min", relative=True, epsilon=0.03, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
