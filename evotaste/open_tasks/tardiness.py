"""Total weighted tardiness on one machine: order jobs of given durations, due dates and weights so that the total
weighted lateness (tardiness: how long a job finishes after its due date, 0 if on time) is least.

Instances as in the OR-Library sets of Crauwels, Potts and Van Wassenhove: durations uniform in 1..100, weights uniform
in 1..10, and due dates uniform in [P (1 - TF - RDD / 2), P (1 - TF + RDD / 2)] (bounds rounded, at least 0; `window`),
where P is the total duration, TF the tardiness factor and RDD the relative range of the due dates, both in hundredths
(the shapes kept are under SETTINGS). No
optimum is known; the reference value is the strong program's on the host with REFERENCE_EFFORT times its search (its
rounds extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, host_call, index_set

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    durations, due, weights = instance["durations"], instance["due"], instance["weights"]
    order = index_set(answer, "the answer", len(durations), len(durations))
    now, total = 0, 0
    for j in order:
        now += durations[j]
        total += weights[j] * max(0, now - due[j])
    return float(total)


def multipliers(p: dict) -> tuple[int, int]:
    """1 - TF - RDD / 2 and 1 - TF + RDD / 2 in thousandths, exactly (TF and RDD are given in hundredths)."""
    tf, rdd = round(100 * p["tf"]), round(100 * p["rdd"])
    if abs(100 * p["tf"] - tf) > 1e-9 or abs(100 * p["rdd"] - rdd) > 1e-9:
        raise ValueError(f"TF and RDD must be given in hundredths, not {p['tf']} and {p['rdd']}")
    return 1000 - 10 * tf - 5 * rdd, 1000 - 10 * tf + 5 * rdd


def window(p: dict, total: int) -> tuple[int, int]:
    """The bounds of the due dates for jobs of total duration `total`: `total` times each multiplier rounded to the
    nearest integer, halves up, in integers; the lower one at least 0."""
    a, b = multipliers(p)
    return max(0, (2 * total * a + 1000) // 2000), (2 * total * b + 1000) // 2000


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    n = p["n"]
    durations = [rng.randint(1, 100) for _ in range(n)]
    weights = [rng.randint(1, 10) for _ in range(n)]
    lo, hi = window(p, sum(durations))
    due = [rng.randint(lo, hi) for _ in range(n)]
    return {"durations": durations, "due": due, "weights": weights}


def describe(p: dict) -> str:
    a, b = multipliers(p)
    lower = f"{a / 1000:g} P" if a > 0 else "0"
    return (f"Each has {p['n']} jobs. Durations are integers drawn uniformly from 1 to 100 and weights integers drawn "
            f"uniformly from 1 to 10; with P the total duration of all jobs, every due date is an integer drawn "
            f"uniformly from {lower} to {b / 1000:g} P (each bound rounded to the nearest integer, halves up).")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def draw(rng: random.Random) -> dict:
    """A setting for the generated training stream: around the fixed settings and wider (never one of them)."""
    while True:
        p = {"n": rng.randint(60, 110), "tf": round(rng.uniform(0.48, 0.62), 2),
             "rdd": round(rng.uniform(0.45, 0.72), 2)}
        if p not in SETTINGS.values():
            return p


# 60 jobs and more: with 50 the dispatching rule's score varies more from one problem to the next (0.69 to 0.82 for the
# mean of four instances). TF 0.5 to 0.6 and RDD 0.5 to 0.7: with more late jobs (TF 0.7 and more, or RDD 0.4 and less)
# the dispatching rule comes within a few percent of the reference and scores 0.8 to 0.95, and with RDD 0.75 to 0.8 at
# TF near 0.6 it scores 0.78 to 0.82; with fewer late jobs (TF 0.4, or due dates reaching beyond 0.9 P) the least cost
# falls to a few hundredths of the trivial order's or to 0, and relative gaps become unstable.
SETTINGS = {
    "n60-tf50-rdd60": {"n": 60, "tf": 0.5, "rdd": 0.6},
    "n60-tf60-rdd70": {"n": 60, "tf": 0.6, "rdd": 0.7},
    "n70-tf55-rdd60": {"n": 70, "tf": 0.55, "rdd": 0.6},
    "n80-tf50-rdd70": {"n": 80, "tf": 0.5, "rdd": 0.7},
    "n80-tf55-rdd50": {"n": 80, "tf": 0.55, "rdd": 0.5},
    "n90-tf60-rdd50": {"n": 90, "tf": 0.6, "rdd": 0.5},
    "n100-tf50-rdd60": {"n": 100, "tf": 0.5, "rdd": 0.6},
    "n100-tf60-rdd60": {"n": 100, "tf": 0.6, "rdd": 0.6},
}

FAMILY = Family(
    name="weighted-tardiness", module="tardiness", function="sequence",
    arguments=(Argument("durations", "list[int]", "the durations of the jobs, positive integers"),
               Argument("due", "list[int]", "the due dates of the jobs, non-negative integers"),
               Argument("weights", "list[int]", "the weights of the jobs, positive integers")),
    returns="list[int]",
    task="The function orders jobs on one machine. The machine starts at time 0 and runs the jobs one after another "
         "in the order given, without pauses, so job j finishes at the total duration of the jobs up to and "
         "including it. A job that finishes at time C is late by C - `due[j]` if that is positive and by 0 "
         "otherwise. The cost is the sum over all jobs of `weights[j]` times the job's lateness; the smaller it is, "
         "the better.",
    answer="the list of all job indices in the order the machine runs them.",
    validity=("the answer is a list of len(durations) distinct integers, each between 0 and len(durations) - 1, so "
              "that every job appears once.",),
    better="for a smaller cost",
    example="`sequence([3, 2, 4], [2, 6, 5], [1, 2, 3], 0)` could return `[2, 0, 1]`: job 2 finishes at 4 (on time), "
            "job 0 at 7 (late by 5, weight 1) and job 1 at 9 (late by 3, weight 2), so the cost is 5 + 6 = 11.",
    sense="min", relative=True, epsilon=0.01, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
