"""Job shop: schedule jobs whose operations need given machines in a given order so that the last operation finishes as
early as possible (the makespan).

Instances as in Taillard's sets: every job visits every machine once, in a random order, with integer durations. The
answer is a start time for every operation; it is valid when every job's operations follow one another and no machine
runs two operations at once. No optimum is known; the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the strong
program itself, which starts from the standard program's schedule, never worse than any cheap schedule).

The scale's anchor (the trivial program) is a schedule that decides nothing: the operations in index order, each as
early as its job and machine allow, on average a third above the reference. Anchored at the jobs run one after another
instead, three to nine times the reference, such a schedule scored 0.66 (the audit of 2026-12-05). The best dispatching
rule closes only about half of the anchor's gap, so the standard program also improves its schedule to a local
optimum.
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, int_list, kind_of

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    jobs = instance["jobs"]
    total = sum(d for job in jobs for _, d in job)
    if type(answer) is not list:
        raise Invalid(f"the answer must be a list, not {kind_of(answer)}")
    if len(answer) != len(jobs):
        raise Invalid(f"the answer has {len(answer)} entries, not {len(jobs)}")
    busy = {}  # machine -> [(start, end)]
    end = 0
    for j, (job, starts) in enumerate(zip(jobs, answer)):
        starts = int_list(starts, f"start[{j}]", len(job), 0, total)
        ready = 0
        for o, ((machine, d), s) in enumerate(zip(job, starts)):
            if s < ready:
                raise Invalid(f"operation {o} of job {j} starts at {s}, before the job's previous operation ends at "
                              f"{ready}")
            ready = s + d
            busy.setdefault(machine, []).append((s, ready, j, o))
        end = max(end, ready)
    for machine, runs in busy.items():
        runs.sort()
        for (s0, e0, j0, o0), (s1, _, j1, o1) in zip(runs, runs[1:]):
            if s1 < e0:
                raise Invalid(f"machine {machine} runs operation {o0} of job {j0} until {e0} and operation {o1} of job "
                              f"{j1} from {s1}")
    return float(end)


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    m = p["machines"]
    return {"jobs": [[[k, rng.randint(1, p["hi"])] for k in rng.sample(range(m), m)] for _ in range(p["jobs"])]}


def describe(p: dict) -> str:
    return (f"Each has {p['jobs']} jobs and {p['machines']} machines; every job visits every machine once, in a random "
            f"order, and every duration is an integer drawn uniformly from 1 to {p['hi']}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


# Every job visits every machine in a random order: 12 to 15 machines, at least 250 operations, at most 24 jobs and at
# most 1.75 times as many jobs as machines. On smaller instances the standard program's result varies so much from
# instance to instance (single instances 0.45 to 1.0 below 180 operations; problems' means 0.57 to 0.81 at 180 to 250)
# that a problem's mean leaves the standard band by its draw; with more jobs per machine the machines' loads bound the
# makespan closely and some instances' standard schedule is optimal (24 jobs on 12 machines: 0.84), and with 5
# machines every schedule can be. Demirkol, Mehta and Uzsoy's two-set orders (the first half of the machines before
# the second) were left out: there the strong program stays 2 to 3% above its own longer run.
SETTINGS = {
    "n21-m12": {"jobs": 21, "machines": 12, "hi": 99},
    "n21-m14-t200": {"jobs": 21, "machines": 14, "hi": 200},
    "n20-m13": {"jobs": 20, "machines": 13, "hi": 99},
    "n22-m13-t200": {"jobs": 22, "machines": 13, "hi": 200},
    "n18-m14": {"jobs": 18, "machines": 14, "hi": 99},
    "n24-m14": {"jobs": 24, "machines": 14, "hi": 99},
    "n17-m15-t200": {"jobs": 17, "machines": 15, "hi": 200},
    "n20-m15": {"jobs": 20, "machines": 15, "hi": 99},
}


def draw(rng: random.Random) -> dict:
    """A setting from the family's ranges (the fixed settings' sizes; durations up to 99 or 200), never one of the fixed
    settings."""
    while True:
        m = rng.randint(12, 15)
        p = {"jobs": rng.randint(-(-250 // m), min(24, 7 * m // 4)), "machines": m, "hi": rng.choice([99, 200])}
        if p not in SETTINGS.values():
            return p


FAMILY = Family(
    name="job-shop", module="jobshop", function="schedule",
    arguments=(Argument("jobs", "list[list[list[int]]]", "the jobs: `jobs[j]` lists job j's operations in the order "
                                                         "they must be done, each as [machine, duration], a machine "
                                                         "number from 0 and a positive integer duration"),),
    returns="list[list[int]]",
    task="The function schedules jobs on machines. Each operation runs on its machine for its duration without "
         "interruption; an operation of a job may start only when the job's previous operation has ended, and a "
         "machine runs at most one operation at a time. The makespan is the time at which the last operation ends; "
         "the smaller it is, the better.",
    answer="a list `start` with one list per job: `start[j][o]` is the time, an integer, at which operation o of job j "
           "starts.",
    validity=("`start` has one list per job, and `start[j]` has one integer per operation of job j, each between 0 "
              "and the total duration of all operations;",
              "every operation of a job starts no earlier than the end of the job's previous operation;",
              "two operations on the same machine do not overlap in time (one may start when the other ends)."),
    better="for a smaller makespan",
    example="`schedule([[[0, 3], [1, 2]], [[1, 4], [0, 1]]], 0)` could return `[[0, 4], [0, 4]]`: job 0 runs on "
            "machine 0 from 0 to 3 and on machine 1 from 4 to 6, job 1 on machine 1 from 0 to 4 and on machine 0 from "
            "4 to 5, so the makespan is 6.",
    sense="min", relative=True, epsilon=0.3, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
