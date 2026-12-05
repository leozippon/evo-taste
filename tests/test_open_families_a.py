"""Eight open-task families: bandwidth, flow-shop, generalised-assignment and graph-partition (training), facility-
location and job-shop (selection) of configs/open-tasks-roles-2.yaml, and colouring and tsp, blind families of
configs/open-tasks-split.yaml. Their validity checks under attack, their statements, their parameter ranges, and the
bands of their reference programs on one fixed and one drawn setting each in the real sandbox (about two minutes,
most of it the reference values: the strong programs at four to eight times their search). The full self-test over
every fixed setting and many draws is run separately; on colouring and tsp nothing but their own reference programs is
ever run. The families are not registered yet, so they are reached through their modules."""

import concurrent.futures
import importlib
import json
import multiprocessing
import random

import numpy as np
import pytest

from evotaste.open_tasks import core
from evotaste.open_tasks.core import Invalid
from evotaste.seeds import stable_seed
from tests.test_open_tasks import COMMON, METHOD_WORDS

MODULES = ("bandwidth", "colouring", "facility", "flowshop", "assignment", "partition", "jobshop", "tsp")


def module(name):
    return importlib.import_module(f"evotaste.open_tasks.{name}")


def _invalid(fam, instance, answers):
    for answer in answers:
        with pytest.raises(Invalid):
            fam.value(instance, answer)


# ---------------------------------------------------------------------------------------------------------------
# Validity under attack (answers reach the scorer as JSON values: NumPy values as the harness converts them). Each
# instance is its family's statement example, so the example's value is checked too.


def test_bandwidth_validity():
    fam = module("bandwidth").FAMILY
    inst = {"n": 4, "edges": [[0, 1], [0, 2], [0, 3], [2, 3]]}
    assert fam.value(inst, [1, 3, 0, 2]) == 2 and fam.value(inst, [0, 1, 2, 3]) == 3
    assert fam.value(inst, core.plain(np.array([1, 3, 0, 2]))) == 2
    _invalid(fam, inst, COMMON + [
        [0, 0, 1, 2], [0, 1, 2], [0, 1, 2, 3, 0],  # a number twice, too few, too many: not a permutation
        [0, 1, 2, 4], [1, 2, 3, 4], [-1, 0, 1, 2],  # out of range, numbered from 1
        [0, 1, 2, True], [0, 1, 2, 3.0], [0, 1, 2, "3"], [0, 1, 2, None], [0, 1, 2, float("nan")],
        core.plain(np.array([1.0, 3.0, 0.0, 2.0])), inst["edges"],
    ])


def test_colouring_validity():
    fam = module("colouring").FAMILY
    inst = {"n": 5, "edges": [[0, 1], [1, 2], [2, 3], [3, 4], [0, 4]]}
    assert fam.value(inst, [3, 0, 3, 1, 0]) == 3 and fam.value(inst, [0, 1, 2, 3, 4]) == 5
    _invalid(fam, inst, COMMON + [
        [0, 0, 1, 0, 1],  # edge [0, 1] in conflict
        [0, 1, 0, 1, 0],  # two colours on an odd cycle: edge [0, 4] in conflict
        [0, 1, 0, 1, None], [0, 1, 0, 1], [0, 1, 0, 1, 2, 0],  # a vertex uncoloured, missing, one too many
        [0, 1, 0, 1, 5], [0, 1, 0, 1, -1],  # colours out of 0..n-1
        [0, 1, 0, 1, True], [0, 1, 0, 1, 2.0], [0, 1, 0, 1, "2"], [0, 1, 0, 1, float("inf")],
    ])


def test_facility_location_validity():
    fam = module("facility").FAMILY
    inst = {"opening": [10, 4, 7], "costs": [[1, 9, 8, 2], [6, 3, 2, 9], [5, 5, 1, 4]]}
    assert fam.value(inst, [0, 1, 1, 0]) == 22 and fam.value(inst, [0, 0, 0, 0]) == 30
    assert fam.value(inst, [2, 2, 2, 2]) == 22  # an open facility's cost counts once
    _invalid(fam, inst, COMMON + [
        [0, 1, 1, 3], [0, 1, 1, -1], [0, 1, 1], [0, 1, 1, 0, 0],
        [0, 1, 1, True], [0, 1, 1, 0.0], [0, 1, 1, None], [0, 1, 1, float("nan")],
        [[0, 1], [1, 3], [1, 2], [0, 2]],  # (facility, cost) pairs, as the invalid program returns
        [0, 1],  # the open facilities instead of one facility per customer
    ])


def test_flow_shop_validity():
    fam = module("flowshop").FAMILY
    inst = {"times": [[3, 2], [1, 4], [2, 2]]}
    assert fam.value(inst, [2, 0, 1]) == 11 and fam.value(inst, [1, 2, 0]) == 9
    assert fam.value(inst, core.plain(np.array([1, 2, 0]))) == 9
    _invalid(fam, inst, COMMON + [
        [0, 1], [0, 1, 2, 0], [0, 0, 1],  # a job missing, one too many, a job twice: not a permutation
        [0, 1, 3], [0, 1, -1], [1, 2, 3],  # out of range, numbered from 1
        [0, 1, True], [0, 1, 2.0], [0, 1, "2"], [0, 1, None], [[0], [1], [2]], [0, 1, float("nan")],
        core.plain(np.array([2.0, 0.0, 1.0])), inst["times"],
    ])


def test_generalised_assignment_validity():
    fam = module("assignment").FAMILY
    inst = {"costs": [[4, 6, 3], [5, 2, 7]], "resources": [[3, 2, 4], [2, 3, 2]], "capacities": [6, 4]}
    assert fam.value(inst, [0, 0, 1]) == 17
    assert fam.value(inst, [1, 0, 0]) == 14  # agent 0 exactly full (2 + 4 = 6)
    _invalid(fam, inst, COMMON + [
        [0, 1, 0],  # agent 0 needs 3 + 4 = 7 > 6
        [0, 1, 1],  # agent 1 needs 3 + 2 = 5 > 4
        [2, 0, 0], [-1, 0, 0], [0, 0], [0, 0, 1, 1],
        [0, 0, True], [0, 0, 1.0], [0, 0, "1"], [0, 0, None], [0, 0, float("nan")],
        [0, 0, 0],  # every job to agent 0: 9 > 6
    ])


def test_graph_partition_validity():
    mod = module("partition")
    fam = mod.FAMILY
    inst = {"n": 4, "edges": [[0, 1, 3], [1, 2, 1], [2, 3, 2], [0, 3, 1]], "k": 2, "capacity": 2}
    assert fam.value(inst, [0, 1, 1, 0]) == 5 and fam.value(inst, [0, 0, 1, 1]) == 2  # parts exactly full
    assert mod.capacity(100, 4) == 26 and mod.capacity(200, 2) == 103 and mod.capacity(400, 8) == 52
    _invalid(fam, inst, COMMON + [
        [0, 0, 0, 1], [1, 1, 1, 1],  # a part over its capacity
        [0, 1, 2, 0], [0, 1, 1, -1], [1, 2, 2, 1],  # parts out of range, numbered from 1
        [0, 0, 1], [0, 0, 1, 1, 0],
        [0, 0, 1, True], [0, 0, 1, 1.0], [0, 0, 1, None], [0, 0, "1", 1], [0, 0, 1, float("nan")],
    ])


def test_job_shop_validity():
    fam = module("jobshop").FAMILY
    inst = {"jobs": [[[0, 3], [1, 2]], [[1, 4], [0, 1]]]}  # all durations together: 10
    assert fam.value(inst, [[0, 4], [0, 4]]) == 6
    assert fam.value(inst, [[1, 4], [0, 4]]) == 6  # operations touching end to start, on a machine and in a job
    assert fam.value(inst, [[0, 10], [0, 4]]) == 12  # the latest allowed start is the total duration
    _invalid(fam, inst, COMMON + [
        [[0, 2], [0, 4]], [[0, 4], [0, 3]],  # an operation before its job's previous one ends
        [[0, 3], [0, 4]], [[0, 4], [2, 6]],  # two operations at once on machine 1
        [[0, 2], [0, 2]],  # valid for the instance with durations [[2, 3], [1, 4]] in the same machine orders
        [[0, 11], [0, 4]], [[-1, 4], [0, 4]], [[0, 10 ** 400], [0, 4]],  # starts out of range
        [[0, 4]], [[0, 4], [0, 4], [0, 4]], [[0, 4], [0]], [[0, 4, 5], [0, 4]], [0, 4, 0, 4],  # wrong shapes
        [[0, 4.0], [0, 4]], [[0, True], [0, 4]], [[0, "4"], [0, 4]], [[0, None], [0, 4]],
        [[0, float("nan")], [0, 4]],
    ])
    other = {"jobs": [[[0, 2], [1, 3]], [[1, 1], [0, 4]]]}
    assert fam.value(other, [[0, 2], [0, 2]]) == 6


def test_tsp_validity():
    fam = module("tsp").FAMILY
    inst = {"points": [[0, 0], [3, 0], [3, 4], [0, 4], [1, 2]]}
    assert fam.value(inst, [0, 1, 4, 2, 3]) == pytest.approx(10 + 4 * 2 ** 0.5)
    assert fam.value(inst, [3, 4, 0, 1, 2]) == fam.value(inst, [0, 1, 2, 3, 4]) == pytest.approx(10 + 2 * 5 ** 0.5)
    _invalid(fam, inst, COMMON + [
        [0, 1, 2, 3], [0, 1, 2, 3, 3], [0, 1, 4, 2, 3, 0],  # a city skipped, repeated, the tour closed by repeating
        [0, 1, 2, 3, 5], [-1, 0, 1, 2, 3], [1, 2, 3, 4, 5],
        [0, 1, 2, 3, True], [0, 1, 2, 3, 4.0], [0, 1, 2, 3, None], [0, 1, 2, 3, float("nan")], inst["points"],
    ])


# ---------------------------------------------------------------------------------------------------------------
# Statements, instances and ranges


@pytest.mark.parametrize("name", MODULES)
def test_statements_state_the_task_and_name_no_method(name):
    mod = module(name)
    fam = mod.FAMILY
    assert fam.module == name and all(core.program_path(fam, kind).exists() for kind in core.KINDS)
    rng = random.Random(stable_seed("test-open-families-a-statement", name))
    for params in [*mod.SETTINGS.values(), *(mod.draw(rng) for _ in range(20))]:
        text = core.statement(fam, params, 4, 2, 1024)
        assert core.signature(fam) in text and "4 hidden instances" in text and "2 seconds of CPU time" in text
        assert not METHOD_WORDS.search(text), METHOD_WORDS.search(text)


@pytest.mark.parametrize("name", MODULES)
def test_draws_are_ranges_off_the_fixed_settings_and_give_valid_instances(name):
    mod = module(name)
    fam = mod.FAMILY
    assert len(mod.SETTINGS) == 8
    rng = random.Random(stable_seed("test-open-families-a-draw", name))
    drawn = [mod.draw(rng) for _ in range(300)]
    assert not [p for p in drawn if p in mod.SETTINGS.values()]
    assert len({json.dumps(p, sort_keys=True) for p in drawn}) > 20  # ranges, not a handful of points
    for params in [next(iter(mod.SETTINGS.values())), *drawn[:3]]:
        inst = fam.generate(params, 11)
        assert inst == fam.generate(params, 11) != fam.generate(params, 12)  # seeded
        assert json.loads(json.dumps(inst)) == inst  # what the harness receives is the instance itself
        fam.value(inst, core.host_call(fam, "trivial", inst, 3))
        with pytest.raises(Invalid):
            fam.value(inst, core.host_call(fam, "invalid", inst, 3))


# ---------------------------------------------------------------------------------------------------------------
# Bands of the reference programs in the real sandbox

# Job-shop schedules that decide nothing; they must stay below the standard band (the audit of 2026-12-05 found the
# first at 0.66 when the anchor was the jobs run one after another).
NO_DECISION = {
    "operations in index order, each as early as possible": """
def schedule(jobs, seed):
    ready, free = [0] * len(jobs), {}
    start = [[0] * len(job) for job in jobs]
    for o in range(max(map(len, jobs))):
        for j, job in enumerate(jobs):
            if o < len(job):
                m, d = job[o]
                s = max(ready[j], free.get(m, 0))
                start[j][o], ready[j], free[m] = s, s + d, s + d
    return start
""",
    "operations in a random order, each as early as possible": """
import random
def schedule(jobs, seed):
    order = [j for j, job in enumerate(jobs) for _ in job]
    random.Random(seed).shuffle(order)
    nxt, ready, free = [0] * len(jobs), [0] * len(jobs), {}
    start = [[0] * len(job) for job in jobs]
    for j in order:
        m, d = jobs[j][nxt[j]]
        s = max(ready[j], free.get(m, 0))
        start[j][nxt[j]], ready[j], free[m] = s, s + d, s + d
        nxt[j] += 1
    return start
""",
}


def _build(job):
    """A problem of four instances (as every problem has: the bands are of four-instance means) with their anchors
    [t, r], built as problems are (BLAS on one thread)."""
    from threadpoolctl import threadpool_limits

    name, params, uid = job
    fam = module(name).FAMILY
    instances, anchors = [], []
    with threadpool_limits(1):
        for i in range(4):
            inst = fam.generate(params, stable_seed("test-open-families-a-instance", uid, i))
            seed = stable_seed("test-open-families-a-run", uid, i)
            instances.append({"instance": inst, "seed": seed})
            anchors.append([core.trivial_value(fam, inst, seed), fam.reference(inst, seed)])
    return {"id": uid, "family": fam.name, "params": params, "instances": instances, "anchors": anchors,
            "time_limit_s": 2, "memory_mb": 1024}


def test_reference_programs_score_in_their_bands_on_a_fixed_and_a_drawn_setting():
    from evotaste.open_tasks.harness import evaluate
    from evotaste.open_tasks.selftest import check

    jobs = []
    for name in MODULES:
        mod = module(name)
        drawn = mod.draw(random.Random(stable_seed("test-open-families-a-band", name)))
        jobs += [(name, next(iter(mod.SETTINGS.values())), f"{name}/fixed"), (name, drawn, f"{name}/drawn")]
    with concurrent.futures.ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as pool:
        problems = list(pool.map(_build, jobs))
    fams = [module(name).FAMILY for name, _, _ in jobs]
    assessed = evaluate([(fam, p, core.program_text(fam, kind)) for fam, p in zip(fams, problems)
                         for kind in core.KINDS])
    for n, p in enumerate(problems):
        scores = dict(zip(core.KINDS, assessed[n * len(core.KINDS):(n + 1) * len(core.KINDS)]))
        assert not check(scores), (p["id"], p["params"], check(scores), {k: a["reward"] for k, a in scores.items()})
    shops = [p for p in problems if p["family"] == "job-shop"]
    controls = evaluate([(module("jobshop").FAMILY, p, text) for p in shops for text in NO_DECISION.values()])
    for n, (p, name) in enumerate((p, name) for p in shops for name in NO_DECISION):
        assert controls[n]["valid"] and controls[n]["reward"] < core.BANDS["standard"][0], (p["id"], name, controls[n])
