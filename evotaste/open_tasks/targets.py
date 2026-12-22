"""Target set selection: choose the cheapest set of vertices to start active so that a threshold process spreads to the
whole graph, a vertex becoming active once at least its threshold of neighbours are (the deterministic linear
threshold model of social influence, Kempe, Kleinberg and Tardos's, in Chen's minimum target set form).

Instances are uniform random graphs, every vertex with at least one neighbour, with thresholds of half the neighbours
(a majority process) and integer costs. Graphs by preferential attachment and random geometric graphs were tried and
left out: on them a program that starts every vertex and drops vertices one at a time, dearest first, while the rest
still activates every vertex reached R on three instances in eight of some setting. A set works exactly when the
vertices can be put in an order in which every vertex outside the set has at least its threshold of neighbours before
it, so the problem is one over orders; an integer program needs ordering variables with weak big-M links. No optimum is
known; the reference value is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds
extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, chosen, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    n, edges, thresholds, costs = instance["n"], instance["edges"], instance["thresholds"], instance["costs"]
    start = index_set(answer, "the answer", n)
    neighbours = [[] for _ in range(n)]
    for u, v in edges:
        neighbours[u].append(v)
        neighbours[v].append(u)
    active = [False] * n
    for v in start:
        active[v] = True
    count = [0] * n
    queue = list(start)
    while queue:
        u = queue.pop()
        for v in neighbours[u]:
            count[v] += 1
            if not active[v] and count[v] >= thresholds[v]:
                active[v] = True
                queue.append(v)
    if not all(active):
        raise Invalid(f"{active.count(False)} vertices never become active, vertex {active.index(False)} among them")
    return float(sum(costs[v] for v in start))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n, degree = p["n"], p["degree"]
    pairs = set()
    while len(pairs) < round(n * degree / 2):
        u, v = rng.sample(range(n), 2)
        pairs.add((min(u, v), max(u, v)))
    has = [0] * n
    for u, v in pairs:
        has[u] += 1
        has[v] += 1
    for v in range(n):  # a vertex without neighbours is joined to a random other one
        if not has[v]:
            u = rng.choice([u for u in range(n) if u != v])
            pairs.add((min(u, v), max(u, v)))
            has[u] += 1
            has[v] += 1
    label = list(range(n))
    rng.shuffle(label)
    edges = sorted(sorted((label[u], label[v])) for u, v in pairs)
    rng.shuffle(edges)
    degrees = [0] * n
    for u, v in edges:
        degrees[u] += 1
        degrees[v] += 1
    return {"n": n, "edges": edges, "thresholds": [(d + 1) // 2 for d in degrees],
            "costs": [rng.randint(1, p["cost"]) for _ in range(n)]}


def describe(p: dict) -> str:
    return (f"Each graph has {p['n']} vertices and {round(p['n'] * p['degree'] / 2)} edges, each a pair of distinct "
            f"vertices drawn uniformly without repetition; a vertex left without neighbours is joined to a random "
            f"other one. The vertices are numbered at random. Each threshold is "
            f"half the vertex's number of neighbours, rounded up, and each cost is drawn uniformly from the integers 1 "
            f"to {p['cost']}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # on graphs of 200 vertices or fewer the strong program reaches its longer run on most instances; with
    # thresholds drawn per vertex, or equal costs, the standard program comes close to it
    "n250-uniform-d8-c100": {"n": 250, "degree": 8, "cost": 100},
    "n300-uniform-d6-c100": {"n": 300, "degree": 6, "cost": 100},
    "n350-uniform-d8-c10": {"n": 350, "degree": 8, "cost": 10},
    "n400-uniform-d6-c10": {"n": 400, "degree": 6, "cost": 10},
    "n450-uniform-d6-c100": {"n": 450, "degree": 6, "cost": 100},
    "n500-uniform-d8-c100": {"n": 500, "degree": 8, "cost": 100},
    "n600-uniform-d6-c100": {"n": 600, "degree": 6, "cost": 100},
    "n600-uniform-d8-c10": {"n": 600, "degree": 8, "cost": 10},
}

FAMILY = Family(
    name="target-set-selection", module="targets", function="start",
    arguments=(Argument("n", "int", "the number of vertices, 0 to n - 1"),
               Argument("edges", "list[list[int]]", "the edges, each a pair [u, v] of distinct vertices, no pair "
                                                    "twice; every vertex has at least one neighbour"),
               Argument("thresholds", "list[int]", "the threshold of each vertex, between 1 and its number of "
                                                   "neighbours"),
               Argument("costs", "list[int]", "the cost of each vertex, a positive integer")),
    returns="list[int]",
    task="The function chooses vertices to start active. Then every vertex that has at least as many active "
         "neighbours as its threshold becomes active too, again and again, until no further vertex does. In the end "
         "every vertex must be active. The smaller the total cost of the vertices chosen to start, the better.",
    answer="a list of the vertices chosen to start, in any order.",
    validity=("the answer is a list of distinct integers between 0 and n - 1;",
              "starting from them, every vertex becomes active."),
    better="for a smaller total cost",
    example="with the path `edges = [[0, 1], [1, 2], [2, 3]]`, `thresholds = [1, 2, 1, 1]` and `costs = [5, 1, 4, "
            "2]`, `start(4, edges, thresholds, costs, 0)` could return `[0, 2]`, of cost 9: vertex 1 then has two "
            "active neighbours and vertex 3 one, enough for both. `[1]` costs 1: vertices 0 and 2 have their one "
            "active neighbour, and then vertex 3 has vertex 2. `[3]` is not valid: vertex 2 becomes active, but "
            "vertex 1 never has two active neighbours, so vertices 1 and 0 stay inactive.",
    sense="min", relative=True, epsilon=0.1, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=chosen)
