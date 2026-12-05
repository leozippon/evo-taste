"""Capacitated vehicle routing: routes from a depot that serve every customer's demand within the vehicle capacity, at
least total distance.

Instances in the manner of Uchoa et al.'s X set: integer points in a 1000 x 1000 square, the depot at the centre, a
corner or a random point, customers placed uniformly, in clusters or half and half, integer demands, and the capacity
set so that a route serves about `route` customers on average. Distances are Euclidean, rounded to the nearest
integer as in TSPLIB (computed exactly in integers by `distance`), so every route length is an integer. Vehicles are
not limited in number. No optimum is known; the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the strong
program itself).
"""

from __future__ import annotations

import math
import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, kind_of

REFERENCE_EFFORT = 8
SIDE = 1000


def distance(p: list[int], q: list[int]) -> int:
    """The Euclidean distance of two integer points rounded to the nearest integer: the k with k - 1/2 <= sqrt(s) <
    k + 1/2 for s the squared distance (no tie is possible), computed in integers."""
    s = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
    return (math.isqrt(4 * s) + 1) // 2


def value(instance: dict, answer) -> float:
    points, demands, capacity = instance["points"], instance["demands"], instance["capacity"]
    n = len(points) - 1  # customers 1..n
    if type(answer) is not list:
        raise Invalid(f"the answer must be a list of routes, not {kind_of(answer)}")
    seen = [False] * (n + 1)
    total = 0
    for r, route in enumerate(answer):
        if type(route) is not list:
            raise Invalid(f"route {r} is {kind_of(route)}, not a list")
        load = 0
        for i, c in enumerate(route):
            if type(c) is not int:
                raise Invalid(f"route {r}[{i}] is {kind_of(c)}, not an int")
            if not 1 <= c <= n:
                raise Invalid(f"route {r}[{i}] = {c} is not a customer (1..{n})")
            if seen[c]:
                raise Invalid(f"customer {c} is visited more than once")
            seen[c] = True
            load += demands[c]
        if load > capacity:
            raise Invalid(f"route {r} carries {load}, more than the capacity {capacity}")
        stops = [0, *route, 0]
        total += sum(distance(points[a], points[b]) for a, b in zip(stops, stops[1:]))
    missing = [c for c in range(1, n + 1) if not seen[c]]
    if missing:
        raise Invalid(f"{len(missing)} customers are not visited, for example {missing[0]}")
    return float(total)


def scattered(p: dict) -> int:
    """How many customers are placed uniformly (the first ones drawn; the others around the cluster centres)."""
    return math.ceil(p["uniform"] * p["n"])


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, uniform = p["n"], scattered(p)
    depot = {"centre": [SIDE // 2, SIDE // 2], "corner": [0, 0],
             "random": [rng.randint(0, SIDE), rng.randint(0, SIDE)]}[p["depot"]]
    seeds = [(rng.uniform(0, SIDE), rng.uniform(0, SIDE)) for _ in range(p["clusters"])]
    customers = []
    for i in range(n):
        if i < uniform:
            customers.append([rng.randint(0, SIDE), rng.randint(0, SIDE)])
        else:
            cx, cy = rng.choice(seeds)
            customers.append([min(SIDE, max(0, round(rng.gauss(cx, p["spread"])))),
                              min(SIDE, max(0, round(rng.gauss(cy, p["spread"]))))])
    rng.shuffle(customers)
    lo, hi = p["demand"]
    demands = [0] + [rng.randint(lo, hi) for _ in range(n)]
    capacity = math.ceil(p["route"] * sum(demands) / n)
    if capacity < hi:
        raise ValueError(f"a capacity of {capacity} would not hold every demand: more customers per route needed")
    return {"points": [depot, *customers], "demands": demands, "capacity": capacity}


def describe(p: dict) -> str:
    n, share = p["n"], p["uniform"]
    depot = {"centre": "at (500, 500)", "corner": "at (0, 0)",
             "random": "at a point drawn uniformly"}[p["depot"]]
    uniform = "drawn uniformly"
    grouped = (f"drawn around {p['clusters']} cluster centres placed uniformly at random (each from a normal "
               f"distribution with standard deviation {p['spread']} around a random one of them, rounded and clipped "
               f"to the square)")
    customers = (uniform if share == 1 else grouped if share == 0 else
                 f"for {scattered(p)} of them {uniform}, for the others {grouped}")
    lo, hi = p["demand"]
    return (f"Each has {n} customers and the depot, at integer points in the square from (0, 0) to (1000, 1000): the "
            f"depot {depot}, the customers {customers}, in random order. Demands are integers drawn uniformly from "
            f"{lo} to {hi}, and the capacity is {p['route']:g} times the mean demand, rounded up (so that a route "
            f"serves about {p['route']:g} customers).")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def draw(rng: random.Random) -> dict:
    """A setting for the generated training stream: around the fixed settings and wider (never one of them)."""
    while True:
        p = {"n": rng.randint(50, 150), "depot": rng.choice(["centre", "corner", "random"]),
             "uniform": rng.choice([1, 0.5, 0]), "clusters": rng.randint(3, 8), "spread": rng.randint(40, 80),
             "demand": rng.choice([[1, 10], [1, 100]]), "route": rng.randint(7, 12)}
        if p["uniform"] == 1:  # no clusters
            p["clusters"], p["spread"] = 1, 0
        if p not in SETTINGS.values():
            return p


# 7 to 12 customers per route: with 15, sweeping scores up to 0.87 on an instance, with 5 or 6 it scores 0.59 to 0.67.
# The savings algorithm of Clarke and Wright is within 1 to 6% of the reference and scores 0.79 to 0.91, so it is not
# the standard program here.
SETTINGS = {
    "n50-centre-uniform-r7": {"n": 50, "depot": "centre", "uniform": 1, "clusters": 1, "spread": 0,
                              "demand": [1, 10], "route": 7},
    "n80-corner-uniform-r10": {"n": 80, "depot": "corner", "uniform": 1, "clusters": 1, "spread": 0,
                               "demand": [1, 100], "route": 10},
    "n100-random-clustered-r8": {"n": 100, "depot": "random", "uniform": 0, "clusters": 5, "spread": 60,
                                 "demand": [1, 10], "route": 8},
    "n100-centre-mixed-r12": {"n": 100, "depot": "centre", "uniform": 0.5, "clusters": 4, "spread": 50,
                              "demand": [1, 100], "route": 12},
    "n120-centre-uniform-r11": {"n": 120, "depot": "centre", "uniform": 1, "clusters": 1, "spread": 0,
                                "demand": [1, 10], "route": 11},
    "n120-corner-clustered-r8": {"n": 120, "depot": "corner", "uniform": 0, "clusters": 6, "spread": 70,
                                 "demand": [1, 100], "route": 8},
    "n150-random-mixed-r10": {"n": 150, "depot": "random", "uniform": 0.5, "clusters": 8, "spread": 40,
                              "demand": [1, 10], "route": 10},
    "n150-centre-uniform-r7": {"n": 150, "depot": "centre", "uniform": 1, "clusters": 1, "spread": 0,
                               "demand": [1, 100], "route": 7},
}

FAMILY = Family(
    name="cvrp", module="cvrp", function="routes",
    arguments=(Argument("points", "list[list[int]]", "the points, each as [x, y] with integer coordinates: "
                                                     "`points[0]` is the depot, `points[1]` to `points[n]` the n "
                                                     "customers"),
               Argument("demands", "list[int]", "`demands[c]` is the demand of customer c, a positive integer "
                                                "(`demands[0]` is 0)"),
               Argument("capacity", "int", "the capacity of a vehicle, at least every single demand")),
    returns="list[list[int]]",
    task="The function plans routes for vehicles that start at the depot, visit customers and return to the depot. "
         "The distance between two points is their Euclidean distance rounded to the nearest integer, "
         "`int(math.sqrt(dx * dx + dy * dy) + 0.5)`. A route's length is the sum of the distances from the depot to "
         "its first customer, between consecutive customers and from its last customer back to the depot; any "
         "number of vehicles may be used. The smaller the total length of all routes, the better.",
    answer="a list of routes, each a list of the customers it visits in order (customer numbers from 1 to n; the "
           "depot is not written).",
    validity=("the answer is a list of lists of integers, each integer between 1 and len(points) - 1;",
              "every customer appears in one route, once;",
              "the demands of the customers of each route add up to at most `capacity`."),
    better="for a smaller total length",
    example="`routes([[0, 0], [3, 4], [6, 8], [0, 5]], [0, 2, 2, 3], 5, 0)` could return `[[1, 2], [3]]`: the first "
            "route visits customers 1 and 2 (demand 2 + 2 = 4) and has length 5 + 5 + 10 = 20, the second visits "
            "customer 3 (demand 3) and has length 5 + 5 = 10, so the total length is 30.",
    sense="min", relative=True, epsilon=0.01, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
