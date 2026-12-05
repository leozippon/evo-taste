"""Eight further open-task families: independent-set, max-sat, quadratic-assignment (training), linear-ordering
(selection), cvrp, strip-packing, closest-string, weighted-tardiness (blind; only their own reference programs are ever
run on them). Their validity checks under attack, their statements, their parameter draws, and the bands of the
reference programs in the real sandbox on one fixed and one drawn setting of each (about a minute: the references are
the strong programs at eight times their search). The self-test over every fixed setting and many draws is run by hand.

The families are not registered yet, so they are reached through their modules, and problems are built here as
`problems.build_problem` builds them (which refuses unregistered and blind families)."""

import concurrent.futures
import importlib
import json
import math
import multiprocessing
import random
import re
from fractions import Fraction

import numpy as np
import pytest

from evotaste.open_tasks import core, harness, problems
from evotaste.open_tasks.core import Invalid
from evotaste.open_tasks.selftest import check
from evotaste.seeds import stable_seed
from tests.test_open_tasks import METHOD_WORDS

MODULES = {"independent-set": "independentset", "max-sat": "maxsat", "quadratic-assignment": "qap",
           "linear-ordering": "linearordering", "cvrp": "cvrp", "strip-packing": "strippacking",
           "closest-string": "closeststring", "weighted-tardiness": "tardiness"}
# the cheapest fixed setting of each family, for the bands in the sandbox
CHEAPEST = {"independent-set": "gnp-n300-d8", "max-sat": "n150-m450-k2", "quadratic-assignment": "uniform-n20",
            "linear-ordering": "hidden-n60-l59", "cvrp": "n50-centre-uniform-r7", "strip-packing": "w100-n40",
            "closest-string": "n8-l200-a4", "weighted-tardiness": "n60-tf50-rdd60"}
TAG = "open-families-b-test"


def module(name):
    return importlib.import_module(f"evotaste.open_tasks.{MODULES[name]}")


def family(name):
    return module(name).FAMILY


# ---------------------------------------------------------------------------------------------------------------
# Validity under attack (answers reach the scorer as JSON values)

COMMON = [None, {"a": 1}, "0 1 2", 3, 2.5, True]  # not of the answer's type at all
NAN = float("nan")


def _invalid(name, instance, answers):
    for answer in answers:
        with pytest.raises(Invalid):
            family(name).value(instance, answer)


def _permutation_attacks(n):
    """Answers that are not a permutation of 0..n-1 (n >= 3)."""
    good = list(range(n))
    return [good[:-1], good + [0], [0, 0] + good[2:], good[:-1] + [n], [-1] + good[1:], good[:-1] + [True],
            good[:-1] + [float(n - 1)], good[:-1] + [str(n - 1)], good[:-1] + [NAN], [[x] for x in good],
            [x + 1 for x in good]]


def test_independent_set_validity():
    inst = {"n": 4, "edges": [[0, 1], [1, 2], [2, 3], [0, 3]], "weights": [5, 2, 4, 3]}
    value = family("independent-set").value
    assert value(inst, [0, 2]) == 9 and value(inst, [3, 1]) == 5 and value(inst, []) == 0
    assert value(inst, core.plain(np.array([2, 0]))) == 9  # NumPy answers as the harness converts them
    _invalid("independent-set", inst, COMMON + [
        [0, 1], [0, 2, 3],  # an edge inside the set
        [0, 0], [0, 2, 0], [4], [-1], [True], [0.0], ["0"], [[0]], [0, NAN],
        inst["weights"],  # the weights instead of the vertices
    ])


def test_max_sat_validity():
    inst = {"n": 3, "clauses": [[1, -2], [2, 3], [-1, -3], [-2]], "weights": [4, 1, 2, 3]}
    value = family("max-sat").value
    assert value(inst, [1, 1, 0]) == 7 and value(inst, [1, 0, 0]) == 9 and value(inst, [0, 0, 0]) == 9
    _invalid("max-sat", inst, COMMON + [
        [1, 1], [1, 1, 0, 0], [True, True, False], [1, 1, False], [1, 2, 0], [1, -1, 0], [1.0, 1, 0], ["1", 1, 0],
        [1, 1, None], [1, 1, NAN], "110", [[1], [1], [0]],
    ])


def test_quadratic_assignment_validity():
    inst = {"flow": [[0, 3, 1], [3, 0, 2], [1, 2, 0]], "distance": [[0, 5, 2], [5, 0, 4], [2, 4, 0]]}
    value = family("quadratic-assignment").value
    assert value(inst, [1, 2, 0]) == 42 and value(inst, [0, 2, 1]) == 38  # every pair counted in both orders
    _invalid("quadratic-assignment", inst, COMMON + _permutation_attacks(3))


def test_linear_ordering_validity():
    inst = {"matrix": [[0, 1, 6], [4, 0, 2], [3, 5, 0]]}
    value = family("linear-ordering").value
    assert value(inst, [2, 0, 1]) == 9 and value(inst, [0, 2, 1]) == 12
    _invalid("linear-ordering", inst, COMMON + _permutation_attacks(3))


def test_weighted_tardiness_validity():
    inst = {"durations": [3, 2, 4], "due": [2, 6, 5], "weights": [1, 2, 3]}
    value = family("weighted-tardiness").value
    assert value(inst, [2, 0, 1]) == 11 and value(inst, [0, 1, 2]) == 13 and value(inst, [1, 2, 0]) == 10
    _invalid("weighted-tardiness", inst, COMMON + _permutation_attacks(3) + [
        sorted(inst["due"]), inst["durations"]])  # due dates or durations instead of jobs


def test_cvrp_validity_and_distances():
    cvrp = module("cvrp")
    inst = {"points": [[0, 0], [3, 4], [6, 8], [0, 5]], "demands": [0, 2, 2, 3], "capacity": 5}
    value = cvrp.FAMILY.value
    assert value(inst, [[1, 2], [3]]) == 30 and value(inst, [[2, 1], [3]]) == 30
    assert value(inst, [[3], [], [2], [1]]) == 40  # an empty route costs nothing
    _invalid("cvrp", inst, COMMON + [
        [[1, 2]],  # customer 3 not served
        [[1, 2], [3], [1]], [[1, 2, 1], [3]],  # served twice
        [[1, 2, 3]], [[3, 1, 2]],  # demand 7 on one route, over the capacity 5
        [[0, 1, 2, 0], [3]], [[1, 2], [3, 0]],  # the depot written as a stop
        [[1, 2], [4]], [[1, 2], [-3]], [[1, 2], [3.0]], [[1, 2], [True]], [[1, 2], ["3"]], [[1, 2], [NAN]],
        [[1, 2], 3], [1, 2, 3], "[[1, 2], [3]]", [[[1, 2]], [3]],
    ])
    assert value(inst, [[1, 3], [2]]) == 5 + 3 + 5 + 10 + 10  # 2 + 3 = 5 is within the capacity
    # distances are rounded to the nearest integer exactly: the stated float formula gives the k with k - 1/2 <=
    # sqrt(s) < k + 1/2, checked in integers, on every squared distance s of the 1000 x 1000 square
    s = np.arange(2 * 1000 ** 2 + 1, dtype=np.int64)
    k = np.floor(np.sqrt(s) + 0.5).astype(np.int64)
    assert (np.maximum(2 * k - 1, 0) ** 2 <= 4 * s).all() and (4 * s < (2 * k + 1) ** 2).all()
    assert [cvrp.distance([0, 0], q) for q in ([1, 1], [1, 2], [2, 3], [3, 4], [0, 0])] == [1, 2, 4, 5, 0]


def test_strip_packing_validity():
    sp = module("strip-packing")
    inst = {"width": 5, "rectangles": [[3, 2], [2, 2], [5, 1]]}
    value = sp.FAMILY.value
    assert value(inst, [[0, 1], [3, 1], [0, 0]]) == 3
    assert value(inst, [[0, 0], [3, 0], [0, 2]]) == 3  # touching edges are allowed
    assert value(inst, [[0, 0], [0, 2], [0, 4]]) == 5
    _invalid("strip-packing", inst, COMMON + [
        [[0, 1], [3, 1]], [[0, 1], [3, 1], [0, 0], [0, 3]],  # too few, too many
        [[0, 0], [3, 0], [0, 1]], [[0, 0], [2, 0], [0, 3]],  # overlaps (the second as if the 3 x 2 were rotated)
        [[0, 1], [4, 1], [0, 0]], [[-1, 1], [3, 1], [0, 0]], [[0, 1], [3, 1], [1, 0]],  # out of the strip
        [[0, -1], [3, 1], [0, 2]], [[0, 1], [3, 1], [0, sp.LIMIT + 1]], [[0, 1], [3, 1], [0, 10 ** 400]],
        [[0, 1], [3, 1], [0, 0.0]], [[0, 1], [3, 1], [0, True]], [[0, 1], [3, 1], [0, NAN]],
        [[0, 1], [3, 1], ["0", "0"]], [[0, 1, 0], [3, 1], [0, 0]], [[0, 1], [3, 1], [0]], [[0, 1], [3, 1], 0],
        [[0, 1, 3, 2], [3, 1, 2, 2], [0, 0, 5, 1]],  # corners with sizes
    ])


def test_closest_string_validity():
    inst = {"strings": ["ACGT", "AGGA", "TCGA"], "alphabet": "ACGT"}
    value = family("closest-string").value
    assert value(inst, "ACGG") == 2 and value(inst, "ACGA") == 1 and value(inst, "GGGG") == 3
    _invalid("closest-string", inst, COMMON + [
        "ACG", "ACGTA", "", "acgg", "ACGN", "AC T", list("ACGG"), ["ACGG"], [0, 1, 2, 3],
    ])


@pytest.mark.parametrize("name", MODULES)
def test_generated_instances_are_seeded_and_their_trivial_answers_valid(name):
    fam = family(name)
    params = fam.settings[CHEAPEST[name]]
    inst = fam.generate(params, 11)
    assert inst == fam.generate(params, 11) != fam.generate(params, 12)  # seeded
    assert json.loads(json.dumps(inst)) == inst  # what the harness receives is the instance itself
    assert math.isfinite(core.trivial_value(fam, inst, 3))
    with pytest.raises(Invalid):
        fam.value(inst, "not an answer")


# ---------------------------------------------------------------------------------------------------------------
# Statements and draws


@pytest.mark.parametrize("name", MODULES)
def test_statements_state_the_task_and_name_no_method(name):
    fam = family(name)
    drawn = [module(name).draw(random.Random(k)) for k in range(20)]
    for params in [*fam.settings.values(), *drawn]:
        text = problems.question(fam, params)
        assert core.signature(fam) in text and "4 hidden instances" in text and "2 seconds of CPU time" in text
        assert f"It must define the function `{fam.function}`." in text
        assert not METHOD_WORDS.search(text), METHOD_WORDS.search(text)


@pytest.mark.parametrize("name", MODULES)
def test_draws_are_seeded_and_never_a_fixed_setting(name):
    draw, fixed = module(name).draw, family(name).settings.values()
    drawn = [draw(random.Random(k)) for k in range(300)]
    assert drawn == [draw(random.Random(k)) for k in range(300)]
    assert not any(p in fixed for p in drawn)
    assert len({json.dumps(p, sort_keys=True) for p in drawn}) > 100  # ranges, not a handful of shapes


class Recording(random.Random):
    """A generator that records the bounds of the draws made from it, in order."""

    def __init__(self, seed):
        super().__init__(seed)
        self.draws = []

    def randint(self, a, b):
        self.draws.append(("randint", a, b))
        return super().randint(a, b)

    def uniform(self, a, b):
        self.draws.append(("uniform", a, b))
        return super().uniform(a, b)

    def gauss(self, mu=0.0, sigma=1.0):
        self.draws.append(("gauss", sigma))
        return super().gauss(mu, sigma)


def _generated(monkeypatch, name, params, seed):
    """The instance of `params` and `seed`, with the draws its generator made."""
    made = []

    def recording(s):
        made.append(Recording(s))
        return made[-1]

    with monkeypatch.context() as m:
        m.setattr(module(name).random, "Random", recording)
        instance = family(name).generate(params, seed)
    assert len(made) == 1
    return instance, made[0].draws


def _settings(name, draws=100):
    return [*family(name).settings.values(), *(module(name).draw(random.Random(k)) for k in range(draws))]


def _number(pattern, text):
    match = re.search(pattern, text)
    return match and int(match[1])


def test_cvrp_descriptions_state_the_numbers_generated(monkeypatch):
    for k, p in enumerate(_settings("cvrp")):
        text = family("cvrp").describe(p)
        inst, draws = _generated(monkeypatch, "cvrp", p, k)
        n = len(inst["points"]) - 1
        assert _number(r"Each has (\d+) customers", text) == n
        assert all(0 <= v <= 1000 for point in inst["points"] for v in point)  # "from (0, 0) to (1000, 1000)"
        if p["depot"] != "random":
            assert f"depot at ({inst['points'][0][0]}, {inst['points'][0][1]})" in text
        sigmas = [d[1] for d in draws if d[0] == "gauss"]  # two per customer placed around a centre
        uniform = (_number(r"for (\d+) of them drawn uniformly", text)
                   or (n if "the customers drawn uniformly" in text else 0))
        assert n - len(sigmas) // 2 == uniform, text
        if sigmas:
            assert set(sigmas) == {_number(r"standard deviation (\d+)", text)}
            assert len([d for d in draws if d[0] == "uniform"]) == 2 * _number(r"around (\d+) cluster centres", text)
        lo, hi = map(int, re.search(r"Demands are integers drawn uniformly from (\d+) to (\d+)", text).groups())
        assert [d for d in draws if d[0] == "randint" and d[1:] != (0, 1000)] == [("randint", lo, hi)] * n
        route = _number(r"the capacity is (\d+) times the mean demand, rounded up", text)
        assert inst["capacity"] == -(-route * sum(inst["demands"]) // n)


def test_weighted_tardiness_descriptions_state_the_numbers_generated(monkeypatch):
    def rounded(x):  # to the nearest integer, halves up
        return math.floor(x + Fraction(1, 2))

    for k, p in enumerate(_settings("weighted-tardiness")):
        text = family("weighted-tardiness").describe(p)
        inst, draws = _generated(monkeypatch, "weighted-tardiness", p, k)
        n = _number(r"Each has (\d+) jobs", text)
        assert n == len(inst["durations"]) and len(draws) == 3 * n
        assert "Durations are integers drawn uniformly from 1 to 100" in text and "from 1 to 10;" in text
        assert draws[:n] == [("randint", 1, 100)] * n and draws[n:2 * n] == [("randint", 1, 10)] * n
        lower, upper = re.search(r"due date is an integer drawn uniformly from (0|[\d.]+ P) to ([\d.]+) P",
                                 text).groups()
        total = sum(inst["durations"])
        lo = 0 if lower == "0" else max(0, rounded(total * Fraction(lower[:-2])))
        assert draws[2 * n:] == [("randint", lo, rounded(total * Fraction(upper)))] * n, text


# ---------------------------------------------------------------------------------------------------------------
# Bands of the reference programs in the sandbox, on one fixed and one drawn setting of each family


def build(job: tuple) -> dict:
    """One problem, as problems.build_problem builds it, for a family reached through its module."""
    from threadpoolctl import threadpool_limits

    uid, name, setting, params = job
    fam = family(name)
    instances, anchors = [], []
    with threadpool_limits(1):
        for i in range(problems.INSTANCES):
            inst = fam.generate(params, stable_seed(f"{TAG}-instance", uid, i))
            run_seed = stable_seed(f"{TAG}-run", uid, i)
            t, r = core.trivial_value(fam, inst, run_seed), fam.reference(inst, run_seed)
            assert core.gap(fam, t, r) > 0
            instances.append({"instance": inst, "seed": run_seed})
            anchors.append([t, r])
    return {"id": uid, "family": name, "setting": setting, "params": params, "instances": instances,
            "anchors": anchors, "time_limit_s": problems.TIME_LIMIT_S, "memory_mb": problems.MEMORY_MB}


@pytest.fixture(scope="module")
def assessed():
    jobs = []
    for name in MODULES:
        jobs.append((f"{name}/{CHEAPEST[name]}", name, CHEAPEST[name], family(name).settings[CHEAPEST[name]]))
        jobs.append((f"{name}/draw", name, None, module(name).draw(random.Random(stable_seed(f"{TAG}-draw", name)))))
    with concurrent.futures.ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as pool:
        built = list(pool.map(build, jobs))
    records = harness.evaluate([(family(p["family"]), p, core.program_text(family(p["family"]), kind))
                                for p in built for kind in core.KINDS])
    k = len(core.KINDS)
    return {p["id"]: dict(zip(core.KINDS, records[n * k:(n + 1) * k])) for n, p in enumerate(built)}


@pytest.mark.parametrize("name", MODULES)
def test_reference_programs_score_in_their_bands(name, assessed):
    for uid in (f"{name}/{CHEAPEST[name]}", f"{name}/draw"):
        assert check(assessed[uid]) == [], uid
