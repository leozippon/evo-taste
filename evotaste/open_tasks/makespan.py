"""Makespan on identical machines: assign jobs of integer durations to machines so that the busiest machine finishes as
early as possible.

Instances are planted: each of the `machines` machines gets a busy time of exactly `length`, cut at random points into
jobs whose durations lie in [lo, hi] (the job count per machine cycles through `pieces`), and the jobs are shuffled. The
durations add up to `machines` x `length`, so the planted schedule is optimal and the reference value is `length`.
Unlike bin counts the makespan is fine-grained, so a schedule a few units over the optimum still scores high.
"""

from __future__ import annotations

import random

from evotaste.open_tasks.binpacking import cut
from evotaste.open_tasks.core import Argument, Family, groups, int_list


def value(instance: dict, answer) -> float:
    durations, m = instance["durations"], instance["machines"]
    machine = int_list(answer, "the answer", len(durations), 0, m - 1)
    load = [0] * m
    for k, d in zip(machine, durations):
        load[k] += d
    return float(max(load))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    lo, hi = p["pieces"]
    durations = []
    for k in range(p["machines"]):
        durations += cut(rng, p["length"], lo + k % (hi - lo + 1), p["lo"], p["hi"])
    rng.shuffle(durations)
    return {"durations": durations, "machines": p["machines"], "optimum": p["length"]}


def jobs(p: dict) -> int:
    lo, hi = p["pieces"]
    return sum(lo + k % (hi - lo + 1) for k in range(p["machines"]))


def describe(p: dict) -> str:
    return (f"Each has {jobs(p)} jobs with integer durations between {p['lo']} and {p['hi']}, drawn at random, and "
            f"{p['machines']} machines.")


def reference(instance: dict, seed: int) -> float:
    return float(instance["optimum"])


SETTINGS = {  # two to six jobs per machine: with more, LPT is within 1% of the optimum
    "n19-m5": {"machines": 5, "length": 1000, "pieces": [3, 5], "lo": 100, "hi": 500},
    "n43-m10": {"machines": 10, "length": 1000, "pieces": [3, 6], "lo": 50, "hi": 500},
    "n51-m15": {"machines": 15, "length": 1000, "pieces": [2, 5], "lo": 80, "hi": 800},
    "n59-m20": {"machines": 20, "length": 10000, "pieces": [2, 4], "lo": 1000, "hi": 7000},
    "n100-m25": {"machines": 25, "length": 1000, "pieces": [2, 6], "lo": 50, "hi": 800},
    "n120-m30": {"machines": 30, "length": 10000, "pieces": [3, 5], "lo": 500, "hi": 5000},
    "n120-m40": {"machines": 40, "length": 1000, "pieces": [3, 3], "lo": 200, "hi": 600},
    "n149-m50": {"machines": 50, "length": 1000, "pieces": [2, 4], "lo": 100, "hi": 700},
}


def draw(rng: random.Random) -> dict:
    """A setting for the training stream, from ranges around the fixed settings: wider in size and in the continuous
    parameters, on the shapes the notes above keep in the standard program's band (so not length 10000 cut in 3 to 5
    jobs of 500 to 5000, where LPT scores 0.75 to 0.83)."""
    shape = rng.randrange(4)
    if shape == 0:
        return {"machines": rng.randint(5, 50), "length": 1000, "pieces": [2, 4], "lo": 100,
                "hi": rng.randint(600, 800)}
    if shape == 1:
        return {"machines": rng.randint(5, 40), "length": 1000, "pieces": [3, 5], "lo": 100, "hi": 500}
    if shape == 2:
        return {"machines": rng.randint(10, 30), "length": 1000, "pieces": [3, 6], "lo": 50, "hi": 500}
    return {"machines": rng.randint(15, 40), "length": 10000, "pieces": [2, 4], "lo": 1000, "hi": 7000}

FAMILY = Family(
    name="makespan", module="makespan", function="schedule",
    arguments=(Argument("durations", "list[int]", "the durations of the jobs, positive integers"),
               Argument("machines", "int", "the number of identical machines, at least 2")),
    returns="list[int]",
    task="The function assigns jobs to identical machines: job i takes `durations[i]` units of time on any machine, "
         "and each machine runs the jobs assigned to it one after another. The makespan is the largest total duration "
         "assigned to one machine; the smaller it is, the better.",
    answer="a list `machine` with one entry per job: `machine[i]` is the machine, an integer from 0 to machines - 1, "
           "that runs job i.",
    validity=("`machine` is a list of len(durations) integers, each between 0 and machines - 1.",),
    better="for a smaller makespan",
    example="`schedule([4, 3, 3, 2, 2], 2, 0)` could return `[0, 1, 1, 0, 1]`: machine 0 runs jobs 0 and 3 (4 + 2 = "
            "6) and machine 1 runs jobs 1, 2 and 4 (3 + 3 + 2 = 8), so the makespan is 8.",
    sense="min", relative=True, epsilon=0.01, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=groups)
