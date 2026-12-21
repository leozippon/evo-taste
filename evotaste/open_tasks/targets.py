"""Target set selection: choose the cheapest set of vertices to start active so that a threshold process spreads to the
whole graph, a vertex becoming active once at least its threshold of neighbours are (the deterministic linear
threshold model of social influence, Kempe, Kleinberg and Tardos's, in Chen's minimum target set form).

Instances are random graphs, uniform or by preferential attachment, every vertex with at least one neighbour, with
thresholds of half the neighbours (a majority process) and integer costs. A set works exactly when the vertices can be
put in an order in which every vertex outside the set has at least its threshold of neighbours before it, so the
problem is one over orders; an integer program needs ordering variables with weak big-M links. No optimum is known; the
reference value is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the
candidate-sized run, so it is never worse than the strong program itself).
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
    if p["graph"] == "uniform":
        while len(pairs) < round(n * degree / 2):
            u, v = rng.sample(range(n), 2)
            pairs.add((min(u, v), max(u, v)))
    else:  # preferential attachment: each new vertex joins degree / 2 earlier ones, chosen by their degree; no vertex
        # is left alone
        ends = list(range(degree // 2 + 1))
        pairs = {(u, v) for u in ends for v in ends if u < v}
        ends = [u for pair in pairs for u in pair]
        for v in range(degree // 2 + 1, n):
            targets = set()
            while len(targets) < degree // 2:
                targets.add(rng.choice(ends))
            for u in sorted(targets):
                pairs.add((u, v))
                ends += [u, v]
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
    k = p["degree"] // 2
    if p["graph"] == "uniform":
        graph = (f"{round(p['n'] * p['degree'] / 2)} edges, each a pair of distinct vertices drawn uniformly without "
                 f"repetition; a vertex left without neighbours is joined to a random other one")
    else:
        graph = (f"edges by preferential attachment: starting from {k + 1} vertices all joined to each other, the "
                 f"others are added one at a time, each joined to {k} earlier ones drawn with probability in "
                 f"proportion to their number of neighbours")
    return (f"Each graph has {p['n']} vertices and {graph}. The vertices are numbered at random. Each threshold is "
            f"half the vertex's number of neighbours, rounded up, and each cost is drawn uniformly from the integers 1 "
            f"to {p['cost']}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # on graphs of 200 vertices or fewer the strong program reaches its longer run on most instances; with
    # thresholds drawn per vertex, or equal costs, the standard program comes close to it
    "n250-uniform-d8-c100": {"n": 250, "graph": "uniform", "degree": 8, "cost": 100},
    "n300-uniform-d6-c100": {"n": 300, "graph": "uniform", "degree": 6, "cost": 100},
    "n300-attach-d6-c10": {"n": 300, "graph": "attach", "degree": 6, "cost": 10},
    "n400-attach-d4-c10": {"n": 400, "graph": "attach", "degree": 4, "cost": 10},
    "n400-uniform-d6-c10": {"n": 400, "graph": "uniform", "degree": 6, "cost": 10},
    "n500-uniform-d8-c100": {"n": 500, "graph": "uniform", "degree": 8, "cost": 100},
    "n500-attach-d6-c100": {"n": 500, "graph": "attach", "degree": 6, "cost": 100},
    "n600-attach-d4-c100": {"n": 600, "graph": "attach", "degree": 4, "cost": 100},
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
    sense="min", relative=True, epsilon=0.25, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=chosen)
