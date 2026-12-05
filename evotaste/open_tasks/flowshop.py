"""Permutation flow shop: order jobs that pass through the same machines in the same order so that the last job
finishes as early as possible (the makespan).

Instances in the manner of Taillard's: integer processing times drawn uniformly from 1 to 99 (or to 999, which leaves
fewer ties). No optimum is known; the reference value is the strong program's on the host with REFERENCE_EFFORT times
its search (its rounds extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, host_call, index_set

REFERENCE_EFFORT = 8


def makespan(times: list[list[int]], order: list[int]) -> int:
    done = [0] * len(times[0])  # when each machine finishes the jobs so far
    for j in order:
        t = 0
        for k, p in enumerate(times[j]):
            t = max(t, done[k]) + p
            done[k] = t
    return done[-1]


def value(instance: dict, answer) -> float:
    times = instance["times"]
    return float(makespan(times, index_set(answer, "the answer", len(times), len(times))))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    return {"times": [[rng.randint(1, p["hi"]) for _ in range(p["machines"])] for _ in range(p["jobs"])]}


def describe(p: dict) -> str:
    return (f"Each has {p['jobs']} jobs and {p['machines']} machines; every processing time is an integer drawn "
            f"uniformly from 1 to {p['hi']}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


# Eight or more machines, at most three jobs per machine and at most about 7,000 = jobs^2 x machines: with five machines
# the insertion heuristic is within 1% of the reference (20 jobs on 5 machines) and with more jobs per machine it comes
# close to the machines' load on some instances (26 jobs on 8 machines: 0.85); on larger instances the strong program,
# whose search costs jobs^2 x machines per round, stays up to 1.5% above its own longer run. Job-correlated times (a
# level per job plus noise) were left out: there the insertion heuristic is within 0.5 to 2.5% of the reference by the
# instance's shape.
SETTINGS = {
    "n15-m10": {"jobs": 15, "machines": 10, "hi": 99},
    "n20-m10": {"jobs": 20, "machines": 10, "hi": 99},
    "n20-m15": {"jobs": 20, "machines": 15, "hi": 99},
    "n18-m20": {"jobs": 18, "machines": 20, "hi": 99},
    "n24-m9": {"jobs": 24, "machines": 9, "hi": 99},
    "n15-m15-t999": {"jobs": 15, "machines": 15, "hi": 999},
    "n20-m12-t999": {"jobs": 20, "machines": 12, "hi": 999},
    "n25-m10-t999": {"jobs": 25, "machines": 10, "hi": 999},
}


def draw(rng: random.Random) -> dict:
    """A setting for the training stream from the family's ranges (sizes around the fixed settings' and wider), never
    one of the fixed settings."""
    while True:
        n = rng.randint(14, 26)
        machines = rng.randint(max(8, -(-n // 3)), min(20, 7000 // n ** 2))
        p = {"jobs": n, "machines": machines, "hi": rng.choice([99, 999])}
        if p not in SETTINGS.values():
            return p


FAMILY = Family(
    name="flow-shop", module="flowshop", function="order",
    arguments=(Argument("times", "list[list[int]]", "the processing times: `times[j][k]` is the time job j needs on "
                                                    "machine k, a positive integer; every job has one entry per "
                                                    "machine"),),
    returns="list[int]",
    task="The function orders jobs that all pass through the same machines 0, 1, ..., m - 1 in that order. Every "
         "machine processes the jobs one at a time in the order chosen, and a job starts on machine k as soon as it "
         "has finished on machine k - 1 and machine k has finished the job before it. The makespan is the time at "
         "which the last job finishes on the last machine; the smaller it is, the better.",
    answer="the order of the jobs: a list of the job indices 0 to len(times) - 1, each once, first job first.",
    validity=("the answer is a list of len(times) distinct integers, each between 0 and len(times) - 1.",),
    better="for a smaller makespan",
    example="`order([[3, 2], [1, 4], [2, 2]], 0)` could return `[2, 0, 1]`: job 2 finishes machine 0 at 2 and "
            "machine 1 at 4; job 0 finishes machine 0 at 5 and machine 1 at 7; job 1 finishes machine 0 at 6 and "
            "machine 1 at 11, so the makespan is 11.",
    sense="min", relative=True, epsilon=0.016, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
