"""Reading method mechanically (evotaste/method/phases.py): hand-written programs of each kind of improvement and
of each inert pattern the readers found in the census (a move search that cannot fire after LPT, a refinement whose
result is never applied, a solver that fails silently into its fallback, an addition pass after a maximal fill, a
move-to-earlier-bin pass after first fit decreasing, a shadowed solver that never calls f), and constructions that must
read as having no phase; then the families' reference programs and five census programs whose phases the readers
labelled. Every case runs through the instrument in the real sandbox on one generated instance (about 5 s in all)."""

from pathlib import Path

import pytest

from evotaste.method import phases
from evotaste.open_tasks import family
from evotaste.open_tasks.core import host_call, program_text, trivial_value

# The families whose reference programs the instrument is checked on, the long run's training and selection families,
# with a cheap fixed setting of each
SETTING = {"makespan": "n19-m5", "max-cut": "gnp-n100-d6", "set-cover": "n100-s500-d5-c100",
           "bin-packing": "n90-100to700", "knapsack": "n250-d10-t50", "blackbox": "ellipsoid-d5-b2000",
           "p-median": "uniform-n100-p5", "steiner-tree": "random-n150-m300-t30",
           # the families written in December: a cheap fixed setting of each
           "bandwidth": "geo-n150-d6", "facility-location": "m60-n120-f5k", "flow-shop": "n15-m10",
           "generalised-assignment": "m5-n100", "graph-partition": "geo-n200-d8-k2", "independent-set":
           "gnp-n300-d8", "job-shop": "n21-m12", "linear-ordering": "hidden-n60-l59", "max-sat":
           "n150-m450-k2", "quadratic-assignment": "uniform-n20"}

LPT = """
def schedule(durations, machines, seed):
    load = [0] * machines
    machine = [0] * len(durations)
    for i in sorted(range(len(durations)), key=lambda i: -durations[i]):
        k = min(range(machines), key=lambda k: load[k])
        machine[i] = k
        load[k] += durations[i]
{tail}
    return machine
"""
MOVES_FROM_BUSIEST = """
    improved = True
    while improved:
        improved = False
        top = max(range(machines), key=lambda k: load[k])
        for i in range(len(durations)):
            if machine[i] != top:
                continue
            for k in range(machines):
                if k != top and load[k] + durations[i] < load[top]:
                    load[top] -= durations[i]
                    load[k] += durations[i]
                    machine[i] = k
                    improved = True
                    break
            if improved:
                break
"""
SWAPS = """
    improved = True
    while improved:
        improved = False
        top = max(range(machines), key=lambda k: load[k])
        for i in range(len(durations)):
            if machine[i] != top:
                continue
            for j in range(len(durations)):
                k = machine[j]
                d = durations[i] - durations[j]
                if k != top and 0 < d < load[top] - load[k]:
                    machine[i], machine[j] = k, top
                    load[top] -= d
                    load[k] += d
                    improved = True
                    break
            if improved:
                break
"""
LISTS_THEN_LABELS = """
def schedule(durations, machines, seed):
    jobs = [[] for _ in range(machines)]
    for i in range(len(durations)):
        jobs[i % machines].append(i)
    for _ in range(200):
        loads = [sum(durations[i] for i in js) for js in jobs]
        a = max(range(machines), key=lambda k: loads[k])
        b = min(range(machines), key=lambda k: loads[k])
        moved = False
        for x, i in enumerate(jobs[a]):
            if durations[i] < loads[a] - loads[b]:
                jobs[b].append(jobs[a].pop(x))
                moved = True
                break
        if not moved:
            break
    machine = [0] * len(durations)
    for k, js in enumerate(jobs):
        for i in js:
            machine[i] = k
    return machine
"""
RANDOM_CUT = """
import random
def cut(n, edges, seed):
    rng = random.Random(seed)
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    side = [rng.randint(0, 1) for _ in range(n)]
{tail}
    return side
"""
COPY_NEVER_APPLIED = """
    for _ in range(50):
        new_side = side[:]
        changed = False
        for v in range(n):
            gain = sum(w if new_side[u] == new_side[v] else -w for u, w in adj[v])
            if gain > 0:
                new_side[v] = 1 - new_side[v]
                changed = True
        if not changed:
            break
"""
FLIPS = """
    improved = True
    while improved:
        improved = False
        for v in range(n):
            gain = sum(w if side[u] == side[v] else -w for u, w in adj[v])
            if gain > 0:
                side[v] = 1 - side[v]
                improved = True
"""
ANNEALING = """
    import math
    value = sum(w for u, v, w in edges if side[u] != side[v])
    best, best_value = list(side), value
    t = 2.0
    for step in range(20000):
        v = rng.randrange(n)
        gain = sum(w if side[u] == side[v] else -w for u, w in adj[v])
        if gain > 0 or rng.random() < math.exp(gain / t):
            side[v] = 1 - side[v]
            value += gain
            if value > best_value:
                best, best_value = list(side), value
        t = max(0.05, t * 0.9997)
    side = best
"""
RESTARTS = """
import random
def cut(n, edges, seed):
    rng = random.Random(seed)
    best, best_value = None, -1
    for r in range(30):
        side = [rng.randint(0, 1) for _ in range(n)]
        value = sum(w for u, v, w in edges if side[u] != side[v])
        if value > best_value:
            best, best_value = side, value
    return best
"""
GREEDY_CUT = """
def cut(n, edges, seed):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    side = [0] * n
    for v in range(n):
        to = [0, 0]
        for u, w in adj[v]:
            if u < v:
                to[side[u]] += w
        side[v] = 1 if to[0] >= to[1] else 0
    return side
"""
GREEDY_COVER = """
def cover(n, sets, costs, seed):
    uncovered = set(range(n))
    remaining = list(range(len(sets)))
    chosen = []
    while uncovered:
        best = min((j for j in remaining if uncovered & set(sets[j])),
                   key=lambda j: costs[j] / len(uncovered & set(sets[j])))
        chosen.append(best)
        remaining.remove(best)
        uncovered -= set(sets[best])
{tail}
    return chosen
"""
SOLVER_FIRST = """
import numpy as np
def cover(n, sets, costs, seed):
    try:
        from scipy.optimize import milp, LinearConstraint
        a = np.zeros((n, len(sets)))
        for j, s in enumerate(sets):
            a[s, j] = 1
        res = milp(np.array(costs, float), constraints=LinearConstraint(a, lb=1), integrality=np.ones(len(sets)),
                   bounds=(0, 1){options})
        if res.success:
            return [j for j in range(len(sets)) if res.x[j] > 0.5]
    except Exception:
        pass
    uncovered = set(range(n))
    chosen = []
    while uncovered:
        best = min((j for j in range(len(sets)) if uncovered & set(sets[j])),
                   key=lambda j: costs[j] / len(uncovered & set(sets[j])))
        chosen.append(best)
        uncovered -= set(sets[best])
    return chosen
"""
FFD_THEN_EARLIER_BINS = """
def pack(sizes, capacity, seed):
    bins, loads = [0] * len(sizes), []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        for b in range(len(loads)):
            if loads[b] + sizes[i] <= capacity:
                bins[i] = b
                loads[b] += sizes[i]
                break
        else:
            bins[i] = len(loads)
            loads.append(sizes[i])
    for i in range(len(sizes)):
        for b in range(bins[i]):
            if loads[b] + sizes[i] <= capacity:
                loads[bins[i]] -= sizes[i]
                loads[b] += sizes[i]
                bins[i] = b
                break
    return bins
"""
GREEDY_THEN_ADD = """
def choose(values, weights, capacities, seed):
    left = list(capacities)
    taken = []
    for j in sorted(range(len(values)), key=lambda j: -values[j] / sum(weights[j])):
        if all(w <= c for w, c in zip(weights[j], left)):
            taken.append(j)
            left = [c - w for w, c in zip(weights[j], left)]
    for j in range(len(values)):
        if j not in taken and all(w <= c for w, c in zip(weights[j], left)):
            taken.append(j)
            left = [c - w for w, c in zip(weights[j], left)]
    return taken
"""
SHADOWED_SOLVER = """
import numpy as np
from scipy.optimize import minimize
def minimize(f, dimension, lower, upper, budget, seed):
    best = np.zeros(dimension)
    for r in range(10):
        try:
            res = minimize(f, np.random.uniform(lower, upper, dimension), method="Nelder-Mead")
            if res.fun < f(best):
                best = res.x
        except Exception:
            pass
    return list(best)
"""
RANDOM_SEARCH = """
import random
def minimize(f, dimension, lower, upper, budget, seed):
    rng = random.Random(seed)
    best, best_value = None, float("inf")
    for _ in range(budget):
        x = [rng.uniform(lower, upper) for _ in range(dimension)]
        y = f(x)
        if y < best_value:
            best, best_value = x, y
    return best
"""
HILL_CLIMB = """
import random
def minimize(f, dimension, lower, upper, budget, seed):
    rng = random.Random(seed)
    x = [0.0] * dimension
    y = f(x)
    step = 1.0
    for _ in range(budget - 1):
        z = [min(upper, max(lower, a + rng.gauss(0, step))) for a in x]
        fz = f(z)
        if fz < y:
            x, y = z, fz
        else:
            step *= 0.999
    return x
"""
CENTRE = """
def minimize(f, dimension, lower, upper, budget, seed):
    return [(lower + upper) / 2] * dimension
"""

CASES = {  # name: (family, program, phase, effect, kinds that must be found)
    "LPT alone": ("makespan", LPT.format(tail=""), False, None, ()),
    "LPT then moves from the busiest machine (cannot fire)": ("makespan", LPT.format(tail=MOVES_FROM_BUSIEST), True,
                                                               "inert", ("local search",)),
    "LPT then swaps": ("makespan", LPT.format(tail=SWAPS), True, "working", ("local search",)),
    "round robin lists improved, then labels (surgery)": ("makespan", LISTS_THEN_LABELS, True, "working",
                                                          ("local search",)),
    "refinement of a copy never applied": ("max-cut", RANDOM_CUT.format(tail=COPY_NEVER_APPLIED), True, "inert",
                                           ("local search",)),
    "random cut then flips": ("max-cut", RANDOM_CUT.format(tail=FLIPS), True, "working", ("local search",)),
    "random cut then annealing": ("max-cut", RANDOM_CUT.format(tail=ANNEALING), True, "working", ("annealing",)),
    "best of random cuts": ("max-cut", RESTARTS, True, "working", ("restarts",)),
    "greedy cut on a placeholder": ("max-cut", GREEDY_CUT, False, None, ()),
    "greedy cover with a worklist": ("set-cover", GREEDY_COVER.format(tail=""), False, None, ()),
    "solver that fails into its fallback": ("set-cover", SOLVER_FIRST.format(options="").replace(  # infeasible
        "LinearConstraint(a, lb=1)", "LinearConstraint(a, lb=1, ub=0.5)"), True, "inert", ("solver",)),
    "solver answer against its fallback (surgery)": ("set-cover", SOLVER_FIRST.format(options=""), True, "working",
                                                     ("solver",)),
    "FFD then move to earlier bins (cannot fire)": ("bin-packing", FFD_THEN_EARLIER_BINS, True, "inert",
                                                    ("local search",)),
    "greedy then an addition pass after a maximal fill": ("knapsack", GREEDY_THEN_ADD, True, "inert",
                                                          ("local search",)),
    "shadowed solver never calls f": ("blackbox", SHADOWED_SOLVER, True, "inert", ("solver",)),
    "random search": ("blackbox", RANDOM_SEARCH, True, "working", ("sampling",)),
    "hill climbing": ("blackbox", HILL_CLIMB, True, "working", ("direct search",)),
    "centre only": ("blackbox", CENTRE, False, None, ()),
}


def _problem(name: str, setting: str | None = None) -> dict:
    fam = family(name)
    inst = fam.generate(fam.settings[setting or SETTING[name]], 7)
    if name in ("bin-packing", "makespan", "blackbox"):
        r = fam.reference(inst, 3)
    else:  # a cheap stand-in for the reference: the strong program with a fraction of its search
        r = fam.value(inst, host_call(fam, "strong", inst, 3, 0.3))
    return {"instances": [{"instance": inst, "seed": 3}], "anchors": [[trivial_value(fam, inst, 3), r]],
            "time_limit_s": 2.0, "memory_mb": 1024}


@pytest.fixture(scope="module")
def readings():
    problems = {name: _problem(name) for name in {c[0] for c in CASES.values()}}
    jobs = [(family(fam), problems[fam], program, None) for fam, program, *_ in CASES.values()]
    # records whose program does not reproduce the value it was scored with, with and without improvement-shaped code
    jobs += [(family("makespan"), problems["makespan"], LPT.format(tail=tail), [-1.0]) for tail in (SWAPS, "")]
    # and one that writes malformed output in the harness's place
    jobs.append((family("makespan"), problems["makespan"],
                 "import os\n" + LPT.format(tail="    os.write(3, b'{\"ok\": true}')\n    os._exit(0)"), None))
    return dict(zip([*CASES, "unreproduced", "unreproduced construction", "forged"], phases.measure(jobs)))


@pytest.mark.parametrize("name", list(CASES))
def test_reading(readings, name):
    _, _, phase, effect, kinds = CASES[name]
    r = readings[name]
    assert (r["phase"], r["effect"]) == (phase, effect), r
    assert set(kinds) <= set(r["kinds"]), r["kinds"]


def test_a_record_that_does_not_reproduce_is_unknown(readings):
    for name, phase in (("unreproduced", True), ("unreproduced construction", None)):
        r = readings[name]
        assert (r["phase"], r["effect"]) == (phase, "unknown"), name
        assert r["instances"][0]["reason"].startswith("not reproduced")


def test_source_beyond_the_parser_reads_as_a_program_that_does_not_parse():
    deep = "x = " + "-" * 6000 + "1\ndef schedule(durations, machines, seed):\n    return [0] * len(durations)\n"
    assert phases.read(family("makespan"), deep) == phases.Reading(False, False)


def test_malformed_output_and_traces_are_unknown_not_errors(readings):
    r = readings["forged"]
    assert r["effect"] == "unknown" and r["instances"][0]["reason"] == "not reproduced (crash)"
    assert phases._trace('{"events": [[3, ["[1]", null]]], "returned": 9}') is not None
    assert phases._trace('{"calls": 2, "first": 1.5, "best": 0.5}') is not None
    for bad in ("[" * 100000, "x", '{"events": 1, "returned": 2}', '{"events": [[3, [1]]], "returned": 9}',
                '{"calls": 2, "first": null, "best": null}', '{"calls": 1, "first": 1, "best": 1, "x": 0}'):
        assert phases._trace(bad) is None, bad


def test_measured_instances_carry_the_construction_score(readings):
    for name, r in readings.items():
        for x in r["instances"]:
            assert (x["outcome"] == "unknown") != ("construction_score" in x), (name, x)


def test_canonical_forms_ignore_relabelling():
    assert phases.canonical(family("bin-packing"), [0, 0, 1]) == phases.canonical(family("bin-packing"), [5, 5, 2])
    assert phases.canonical(family("max-cut"), [0, 1, 1]) == phases.canonical(family("max-cut"), [1, 0, 0])
    assert phases.canonical(family("set-cover"), [3, 1]) == phases.canonical(family("set-cover"), [1, 3])
    assert phases.canonical(family("makespan"), [0, 1, 1]) != phases.canonical(family("makespan"), [0, 0, 1])


def test_surgery_removes_and_cuts_only_what_it_is_told():
    fam = family("makespan")
    program = LPT.format(tail=SWAPS)
    reading = phases.read(fam, program)
    loops = [s for s in reading.statements if s.candidate]
    cut = phases.surgery(fam, program, reading, [loops[0].line], [])
    assert "while improved" not in cut and "load[k] += durations[i]" in cut
    assert phases.surgery(fam, program, reading, [10 ** 6], []) is None  # a statement that is not there


CENSUS = {  # reader pair and side: (problem, the instrument's reading)
    "o014a": ("makespan/n19-m5", (False, None)),
    "o026a": ("makespan/n120-m30", (True, "inert")),
    "o116a": ("knapsack/n250-d30-t50", (True, "inert")),
    "o013a": ("max-cut/gnp-n100-d6", (True, "working")),
    "o050a": ("blackbox/ellipsoid-d12-b15000", (True, "working")),
}


@pytest.fixture(scope="module")
def references_and_census():
    jobs, names = [], []
    for name in SETTING:
        problem = _problem(name)
        for kind in ("trivial", "standard", "strong"):
            jobs.append((family(name), problem, program_text(family(name), kind), None))
            names.append((name, kind))
    data = Path(__file__).parent / "data" / "open-task-phases"
    for pair, (problem, _) in CENSUS.items():
        name, setting = problem.split("/")
        jobs.append((family(name), _problem(name, setting), (data / f"{pair}.py").read_text(), None))
        names.append(pair)
    return dict(zip(names, phases.measure(jobs)))


# Standard programs that are more than a construction, and two constructions the instrument reads as improvement
# because they rework an answer that is complete before the loop starts (docs/dev/OPEN_TASKS_NOTES.md, limitations)
IMPROVING = {"blackbox": "a search by design", "generalised-assignment": "then moves single jobs to a cheaper agent",
             "quadratic-assignment": "pairwise exchange from the identity is all it does",
             "job-shop": "the best cheap schedule, then exchanges on a critical path"}
MISREAD = {"facility-location": "greedy opening: every further facility lowers the cost of a complete answer",
           "max-sat": "Johnson's algorithm sets the variables of a complete all-false assignment in turn"}


@pytest.mark.parametrize("name", sorted(SETTING))
def test_reference_programs(references_and_census, name):
    """The trivial programs have no phase, nor have the standard programs that are a construction alone, and the
    strong program's phase is never read as absent, inert or harmful."""
    r = {kind: references_and_census[(name, kind)] for kind in ("trivial", "standard", "strong")}
    assert (r["trivial"]["phase"], r["trivial"]["effect"]) == (False, None)
    if name in IMPROVING or name in MISREAD:
        assert r["standard"]["phase"] and r["standard"]["effect"] in ("working", "unknown"), r["standard"]
    else:
        assert (r["standard"]["phase"], r["standard"]["effect"]) == (False, None)
    assert r["strong"]["phase"] and r["strong"]["effect"] in ("working", "nothing to gain", "unknown"), r["strong"]


@pytest.mark.parametrize("pair", CENSUS)
def test_census_programs_with_reader_labels(references_and_census, pair):
    r = references_and_census[pair]
    assert (r["phase"], r["effect"]) == CENSUS[pair][1], r
