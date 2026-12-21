"""Orienteering: a tour from a depot through some of the places and back, within a length budget, collecting the most
prize.

Instances in the manner of Tsiligirides's and Fischetti, Salazar and Toth's sets: integer points in a 1000 x 1000
square, the depot at the centre or at a random point, places uniform or in clusters, prizes uniform from 1 to 100 or
growing with the distance from the depot (their generation 3), and a budget that reaches about a third to a half of the
places. Distances are Euclidean, rounded to the nearest integer as in TSPLIB (core.distance), so every tour length is
an integer. No optimum is known; the reference value is the strong program's on the host with REFERENCE_EFFORT times
its search (its rounds extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, clustered_point, distance, host_call, int_list, list_of

REFERENCE_EFFORT = 8
SIDE = 1000


def value(instance: dict, answer) -> float:
    points, prizes, budget = instance["points"], instance["prizes"], instance["budget"]
    n = len(points)
    if len(list_of(answer, "the answer")) > n - 1:
        raise Invalid(f"the answer has {len(answer)} entries, more than the {n - 1} places")
    route = int_list(answer, "the answer", lo=1, hi=n - 1)
    if len(set(route)) != len(route):
        raise Invalid("the answer visits a place more than once")
    stops = [0, *route, 0]
    length = sum(distance(points[a], points[b]) for a, b in zip(stops, stops[1:]))
    if length > budget:
        raise Invalid(f"the tour is {length} long, more than the budget {budget}")
    return float(sum(prizes[i] for i in route))


def canonical(answer: list) -> list:
    """The tour up to its direction."""
    return min(answer, answer[::-1])


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    depot = [SIDE // 2, SIDE // 2] if p["depot"] == "centre" else [rng.randint(0, SIDE), rng.randint(0, SIDE)]
    if p["clusters"]:
        centres = [(rng.uniform(0, SIDE), rng.uniform(0, SIDE)) for _ in range(p["clusters"])]
        places = [clustered_point(centres, p["spread"], SIDE + 1, rng) for _ in range(p["n"])]
    else:
        places = [[rng.randint(0, SIDE), rng.randint(0, SIDE)] for _ in range(p["n"])]
    if p["prizes"] == "uniform":
        prizes = [rng.randint(1, 100) for _ in places]
    else:  # growing with the distance from the depot
        far = [distance(depot, q) for q in places]
        prizes = [1 + 99 * d // max(far) for d in far]
    return {"points": [depot, *places], "prizes": [0, *prizes], "budget": p["budget"]}


def describe(p: dict) -> str:
    depot = "at the centre (500, 500)" if p["depot"] == "centre" else "at a random point of the square"
    where = ("drawn uniformly" if not p["clusters"] else
             f"normally distributed with standard deviation {p['spread']} around {p['clusters']} centres drawn "
             f"uniformly (rounded, and moved onto the square if outside)")
    prizes = ("integers drawn uniformly from 1 to 100" if p["prizes"] == "uniform" else
              "1 + 99 d // D, where d is the place's distance to the depot and D the largest of these distances")
    return (f"Each has {p['n']} places with integer coordinates from 0 to 1000, {where}, the depot {depot}, prizes "
            f"{prizes}, and the budget {p['budget']}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "n100-uniform-b3000": {"n": 100, "depot": "centre", "clusters": 0, "spread": 0, "prizes": "uniform",
                           "budget": 3000},
    "n100-far-b3500": {"n": 100, "depot": "centre", "clusters": 0, "spread": 0, "prizes": "far", "budget": 3500},
    "n150-uniform-b4000": {"n": 150, "depot": "random", "clusters": 0, "spread": 0, "prizes": "uniform",
                           "budget": 4000},
    "n150-clustered-b3000": {"n": 150, "depot": "centre", "clusters": 6, "spread": 60, "prizes": "uniform",
                             "budget": 3000},
    "n200-far-b4500": {"n": 200, "depot": "centre", "clusters": 0, "spread": 0, "prizes": "far", "budget": 4500},
    "n200-clustered-b4500": {"n": 200, "depot": "random", "clusters": 8, "spread": 80, "prizes": "uniform",
                             "budget": 4500},
    "n250-uniform-b5000": {"n": 250, "depot": "centre", "clusters": 0, "spread": 0, "prizes": "uniform",
                           "budget": 5000},
    "n300-clustered-b5000": {"n": 300, "depot": "centre", "clusters": 10, "spread": 70, "prizes": "uniform",
                             "budget": 5000},
}

FAMILY = Family(
    name="orienteering", module="orienteering", function="route",
    arguments=(Argument("points", "list[list[int]]", "the depot `points[0]` and the places `points[1:]`, each as "
                                                     "[x, y], integers"),
               Argument("prizes", "list[int]", "`prizes[i]` is the prize of place i, a positive integer (`prizes[0]` "
                                               "= 0 for the depot)"),
               Argument("budget", "int", "the greatest length the tour may have")),
    returns="list[int]",
    task="The function plans a tour that starts at the depot, visits some of the places, each at most once, and "
         "returns to the depot. The distance between two points is their Euclidean distance rounded to the nearest "
         "integer, and the tour's length, the sum of the distances along it, back to the depot included, may be at "
         "most `budget`. The greater the total prize of the places visited, the better; places need not all be "
         "visited.",
    answer="the list of the places the tour visits, as indices from 1 to len(points) - 1, in the order it visits "
           "them, without the depot: the tour goes from the depot to the first, on to each next one, and from the "
           "last back to the depot. The empty list is the tour that stays at the depot.",
    validity=("the answer is a list of distinct integers, each between 1 and len(points) - 1;",
              "the tour's length, from the depot through the places in the order of the list and back to the depot, "
              "is at most `budget`."),
    better="for a greater total prize",
    example="`route([[0, 0], [3, 0], [3, 4], [0, 9]], [0, 5, 6, 9], 12, 0)` could return `[1, 2]`: the tour goes from "
            "(0, 0) to (3, 0), (3, 4) and back, of length 3 + 4 + 5 = 12, and collects 5 + 6 = 11. Visiting place 3 "
            "as well would make the tour longer than 12.",
    sense="max", relative=True, epsilon=0.22, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
