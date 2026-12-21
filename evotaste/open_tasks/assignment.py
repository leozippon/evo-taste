"""Generalised assignment: assign every job to one agent within the agents' capacities, at least total cost.

Instances as in Chu and Beasley's type D, the hardest of their classes: resource needs uniform from 1 to 100, costs
falling as the needs rise (111 less the need, plus noise), and each agent's capacity 0.8 times the resource all jobs
would need on it, divided by the number of agents. Their types C (costs independent of the needs) and E (costs inverse
to the needs) were left out: there the regret heuristic is 20% (C) or 200% (E) above the reference, too close to the
trivial answer for one score map. An instance on which the trivial program's rule (each job, in order, to the agent
with room where it needs the least resource) places not every job is drawn again, so every instance has a valid answer
(no draw of 1,200 over the ranges needed it); the rule is written here, so that instances do not depend on the
program's file. No optimum is known; the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the strong
program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, int_list

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    costs, resources, capacities = instance["costs"], instance["resources"], instance["capacities"]
    m, n = len(capacities), len(costs[0])
    agent = int_list(answer, "the answer", n, 0, m - 1)
    load = [0] * m
    for j, i in enumerate(agent):
        load[i] += resources[i][j]
    for i in range(m):
        if load[i] > capacities[i]:
            raise Invalid(f"agent {i} needs {load[i]}, more than its capacity {capacities[i]}")
    return float(sum(costs[i][j] for j, i in enumerate(agent)))


def _draw(rng: random.Random, p: dict) -> dict:
    m, n = p["agents"], p["jobs"]
    resources = [[rng.randint(1, 100) for _ in range(n)] for _ in range(m)]
    costs = [[111 - r + rng.randint(-10, 10) for r in row] for row in resources]
    capacities = [int(0.8 * sum(row) / m) for row in resources]
    return {"costs": costs, "resources": resources, "capacities": capacities}


def _fits_in_order(instance: dict) -> bool:
    """Whether giving each job, in order, to the agent with room where it needs the least resource (the lowest-numbered
    of those) places every job: the trivial program's rule, kept here so that instances do not depend on that file."""
    resources, left = instance["resources"], list(instance["capacities"])
    for j in range(len(resources[0])):
        fits = [i for i in range(len(left)) if resources[i][j] <= left[i]]
        if not fits:
            return False
        i = min(fits, key=lambda i: resources[i][j])
        left[i] -= resources[i][j]
    return True


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    while True:
        instance = _draw(rng, p)
        if _fits_in_order(instance):
            return instance


def describe(p: dict) -> str:
    m = p["agents"]
    return (f"Each has {m} agents and {p['jobs']} jobs; every resource need r is an integer drawn uniformly from 1 "
            f"to 100, and its cost is 111 - r plus an integer drawn uniformly from -10 to 10. Each agent's capacity is "
            f"0.8 times the total resource all jobs would need on it, divided by {m} and rounded down. Capacities are "
            f"tight: giving every job the agent where it costs least breaks them, and an answer that breaks a "
            f"capacity scores 0.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "m5-n100": {"agents": 5, "jobs": 100},
    "m5-n200": {"agents": 5, "jobs": 200},
    "m10-n100": {"agents": 10, "jobs": 100},
    "m10-n200": {"agents": 10, "jobs": 200},
    "m20-n100": {"agents": 20, "jobs": 100},
    "m20-n200": {"agents": 20, "jobs": 200},
    "m15-n150": {"agents": 15, "jobs": 150},
    "m8-n150": {"agents": 8, "jobs": 150},
}


def draw(rng: random.Random) -> dict:
    """A setting for the training stream from the family's ranges (sizes around the fixed settings' and wider). It
    may be one of the fixed settings: problems.draw_setting draws again then."""
    p = {"agents": rng.randint(4, 24), "jobs": rng.randrange(60, 201, 10)}
    return p


FAMILY = Family(
    name="generalised-assignment", module="assignment", function="assign",
    arguments=(Argument("costs", "list[list[int]]", "`costs[i][j]` is the cost of giving job j to agent i"),
               Argument("resources", "list[list[int]]", "`resources[i][j]` is the resource job j needs when agent i "
                                                        "does it, a positive integer"),
               Argument("capacities", "list[int]", "`capacities[i]` is the resource agent i has in all")),
    returns="list[int]",
    task="The function gives every job to one agent. The jobs given to an agent may together need no more resource "
         "than the agent's capacity. The cost of an assignment is the total cost of giving each job to its agent; the "
         "smaller it is, the better.",
    answer="a list `agent` with one entry per job: `agent[j]` is the agent, an integer from 0 to len(capacities) - 1, "
           "that does job j.",
    validity=("`agent` is a list of len(costs[0]) integers, each between 0 and len(capacities) - 1;",
              "for every agent i, the resources[i][j] of the jobs j given to it add up to at most capacities[i]."),
    better="for a smaller cost",
    example="`assign([[4, 6, 3], [5, 2, 7]], [[3, 2, 4], [2, 3, 2]], [6, 4], 0)` could return `[0, 0, 1]`: agent 0 "
            "does jobs 0 and 1, which need 3 + 2 = 5 of its capacity 6, and agent 1 does job 2, which needs 2 of its "
            "capacity 4; the cost is 4 + 6 + 7 = 17.",
    sense="min", relative=True, epsilon=0.05, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
