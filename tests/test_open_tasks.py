"""Open tasks: the roles and the blind refusal, the scorers' validity checks under attack, the score map, the
statements, the problems of a run (fixed set and stream), and the harness in the real sandbox (clock, libraries,
determinism, CPU time, crashes, untrusted return values, every case that scores zero). The bands of the reference
programs on every setting are checked by the self-test (python -m evotaste.open_tasks.selftest), which takes minutes."""

import collections
import json
import math
import random
import re

import pytest

from evotaste import open_tasks
from evotaste.open_tasks import core, harness, problems, selftest
from evotaste.open_tasks.core import Invalid, score
from evotaste.open_tasks.harness import extract_program
from tests.engine_fakes import answer

TRAINING = ["bin-packing", "makespan", "p-median", "set-cover", "steiner-tree"]
SELECTION = ["blackbox", "knapsack", "max-cut"]
OPEN = sorted(TRAINING + SELECTION)
BLIND = ["closest-string", "colouring", "cvrp", "strip-packing", "tsp", "weighted-tardiness"]


# ---------------------------------------------------------------------------------------------------------------
# Roles and the blind line


def test_every_role_is_a_seeded_draw_of_a_committed_file():
    roles = open_tasks.roles()
    by_role = {r: sorted(n for n, x in roles.items() if x == r) for r in ("training", "selection", "blind")}
    assert by_role["blind"] == BLIND and len(roles) == 24
    assert (len(by_role["training"]), len(by_role["selection"])) == (12, 6)
    assert set(TRAINING) <= set(by_role["training"]) and set(SELECTION) <= set(by_role["selection"])
    assert open_tasks.families("training") == TRAINING and open_tasks.families("selection") == SELECTION
    assert open_tasks.families() == OPEN  # the registered ones; never a blind one
    with pytest.raises(open_tasks.Blind):
        open_tasks.families("blind")
    with pytest.raises(ValueError):
        open_tasks.families("held-back")


@pytest.mark.parametrize("file, old, new", [
    ("SPLIT_FILE", "held_back: [colouring, cvrp,", "held_back: [bin-packing, cvrp,"),  # a blind family opened
    ("ROLES_FILE", "training: [bin-packing,", "training: [blackbox,"),  # a selection family trained on
    ("ROLES_2_FILE", "blind: [closest-string, weighted-tardiness]", "blind: [closest-string, max-sat]"),
    ("ROLES_2_FILE", "seed: 20261205", "seed: 20261206"),
])
def test_a_draw_file_that_does_not_record_its_draw_is_refused(tmp_path, monkeypatch, file, old, new):
    text = getattr(open_tasks, file).read_text()
    assert old in text
    (tmp_path / "tampered.yaml").write_text(text.replace(old, new))
    monkeypatch.setattr(open_tasks, file, tmp_path / "tampered.yaml")
    open_tasks.roles.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="not the seeded draw"):
            open_tasks.roles()
    finally:
        monkeypatch.undo()
        open_tasks.roles.cache_clear()


@pytest.mark.parametrize("name", BLIND)
def test_every_entry_point_refuses_a_blind_family(name, monkeypatch):
    with pytest.raises(open_tasks.Blind):
        open_tasks.family(name)
    with pytest.raises(open_tasks.Blind):
        open_tasks.module(name)
    # even with code registered for it, nothing is built, drawn, scored or self-tested
    monkeypatch.setitem(open_tasks.MODULES, name, "makespan")
    assert name not in open_tasks.families() and name not in open_tasks.families("training")
    with pytest.raises(open_tasks.Blind):
        open_tasks.families("blind")
    with pytest.raises(open_tasks.Blind):
        problems.build_problem((f"{name}/x", name, "x", {}, "open-tasks", (0, name, "x")))
    with pytest.raises(open_tasks.Blind):
        problems.fixed_jobs(0, [name])
    with pytest.raises(ValueError, match="not a training family"):
        problems.draw_setting(name, random.Random(0))
    with pytest.raises(open_tasks.Blind):
        harness.score_attempts([({"family": name}, answer("makespan", "trivial"), "stop")])
    with pytest.raises(open_tasks.Blind):
        selftest.main(["--families", name])


def test_only_a_receipt_unseals_the_blind_families_and_only_in_its_own_process(monkeypatch):
    monkeypatch.setattr(open_tasks, "_UNSEALED", None)  # restored when the test ends
    registered = sorted(n for n in open_tasks.MODULES if open_tasks.roles()[n] == "blind")
    monkeypatch.setattr(open_tasks, "MODULES", {**{n: m for n, m in open_tasks.MODULES.items() if n not in registered},
                                                "tsp": "makespan"})  # code under one blind family's name
    for forged in (None, "a ledger line", open_tasks.Receipt(""), object()):
        with pytest.raises(open_tasks.Blind):
            open_tasks.unseal(forged)
        with pytest.raises(open_tasks.Blind):
            open_tasks.family("tsp")
    receipt = open_tasks.Receipt("| 2026-12-05 | run | ... |\n")
    open_tasks.unseal(receipt)
    assert open_tasks.family("tsp").function == "schedule" and open_tasks.families("blind") == ["tsp"]
    assert "tsp" not in open_tasks.families()  # never among the families a run trains or probes on
    assert "tsp" not in [j[1] for j in problems.fixed_jobs(0)]
    with pytest.raises(ValueError, match="not a training family"):
        problems.draw_setting("tsp", random.Random(0))
    # the processes that build problems are sealed unless they are handed the receipt
    with problems.builders() as pool:
        with pytest.raises(open_tasks.Blind):
            pool.submit(open_tasks.families, "blind").result()
    with problems.builders(receipt) as pool:  # unsealed: the blind families registered in a fresh process
        assert pool.submit(open_tasks.families, "blind").result() == registered


def test_an_unknown_or_unregistered_family_is_refused():
    with pytest.raises(KeyError):
        open_tasks.family("sudoku")
    assert open_tasks.roles()["max-sat"] == "training"  # drawn, but its code is not registered
    with pytest.raises(KeyError):
        open_tasks.family("max-sat")
    with pytest.raises(ValueError, match="not a training family"):
        problems.draw_setting("knapsack", random.Random(0))  # a selection family is never trained on


# ---------------------------------------------------------------------------------------------------------------
# Validity under attack (answers reach the scorer as JSON values)

COMMON = [None, {"a": 1}, "0 1 2", 3, 2.5, True]  # not a list at all


def _invalid(fam, instance, answers):
    for candidate in answers:
        with pytest.raises(Invalid):
            fam.value(instance, candidate)


def test_bin_packing_validity():
    fam = open_tasks.family("bin-packing")
    inst = {"sizes": [5, 5, 3], "capacity": 10, "optimum": 2}
    assert fam.value(inst, [0, 0, 1]) == 2  # a bin exactly full is valid
    assert fam.value(inst, [2, 2, 0]) == 2 and fam.value(inst, [0, 1, 2]) == 3
    _invalid(fam, inst, COMMON + [
        [0, 0, 0],  # 13 > 10
        [0, 0], [0, 0, 1, 1],  # an item missing, one too many
        [0, 0, 3], [0, 0, -1],  # bin numbers out of range
        [0, 0, True], [0, 0, 1.0], [0, 0, "1"], [0, 0, None], [0, 0, [1]], [0, 0, float("nan")],
        [5, 5, 3],  # the instance's own sizes
    ])


def test_makespan_validity():
    fam = open_tasks.family("makespan")
    inst = {"durations": [4, 3, 3], "machines": 2, "optimum": 5}
    assert fam.value(inst, [0, 1, 1]) == 6 and fam.value(inst, [0, 0, 0]) == 10
    _invalid(fam, inst, COMMON + [[0, 1, 2], [0, -1, 1], [0, 1], [0, 1, 1, 0], [0, 1, True], [0, 1, 1.0],
                                  [4, 3, 3]])


def test_knapsack_validity():
    fam = open_tasks.family("knapsack")
    inst = {"values": [10, 7, 8], "weights": [[3, 5], [4, 1], [2, 4]], "capacities": [6, 6]}
    assert fam.value(inst, [1, 2]) == 15 and fam.value(inst, []) == 0
    _invalid(fam, inst, COMMON + [
        [0, 2],  # dimension 0 fits (5), dimension 1 does not (9 > 6)
        [1, 1], [1, 3], [-1], [1, True], [1.0], ["1"], [[1]],
        [10, 7, 8], inst["values"][:1],  # the instance's values as indices (out of range; 10)
    ])


def test_max_cut_validity():
    fam = open_tasks.family("max-cut")
    inst = {"n": 3, "edges": [[0, 1, 2], [1, 2, 5]]}
    assert fam.value(inst, [0, 1, 0]) == 7 and fam.value(inst, [0, 0, 0]) == 0
    _invalid(fam, inst, COMMON + [[0, 1, 2], [1, 2, 1], [0, 1], [0, 1, 0, 1], [False, True, False], [0, 1.0, 0],
                                  [0, -1, 0], inst["edges"]])


def test_p_median_validity():
    fam = open_tasks.family("p-median")
    inst = {"points": [[0, 0], [1, 0], [10, 0], [11, 1]], "p": 2}
    assert fam.value(inst, [0, 2]) == pytest.approx(1 + math.sqrt(2))
    _invalid(fam, inst, COMMON + [[0], [0, 1, 2], [0, 0], [0, 4], [0, -1], [0, True], [0, 2.0],
                                  [[0, 0], [10, 0]]])  # the centres' coordinates instead of their indices


def test_set_cover_validity():
    fam = open_tasks.family("set-cover")
    inst = {"n": 4, "sets": [[0, 1], [1, 2, 3], [0, 3], [2]], "costs": [3, 4, 2, 1]}
    assert fam.value(inst, [0, 1]) == 7 and fam.value(inst, [3, 2, 0]) == 6
    _invalid(fam, inst, COMMON + [[], [0], [2, 3], [0, 0, 1], [0, 4], [0, -1], [0, True], [0, 1.0],
                                  inst["sets"], inst["costs"]])


def test_steiner_tree_validity():
    fam = open_tasks.family("steiner-tree")
    inst = {"n": 4, "edges": [[0, 1, 2], [1, 2, 2], [0, 3, 1], [2, 3, 5], [1, 3, 1]], "terminals": [0, 2]}
    assert fam.value(inst, [2, 4, 1]) == 4 and fam.value(inst, [0, 1, 2, 3, 4]) == 11
    _invalid(fam, inst, COMMON + [[], [2, 4], [0, 2], [2, 2, 4, 1], [2, 4, 5], [2, 4, -1], [2, 4, True],
                                  [2.0, 4, 1], [[0, 3], [1, 3], [1, 2]], inst["terminals"]])


def test_blackbox_validity():
    fam = open_tasks.family("blackbox")
    inst = fam.generate({"kind": "ellipsoid", "dimension": 3, "budget": 10}, 7)
    centre = fam.value(inst, [0, 0, 0])
    assert centre == pytest.approx(1.0)  # values are relative to the centre of the box
    c = inst["function"]["shift"]
    assert fam.value(inst, c) == pytest.approx(0.0, abs=1e-20)  # the minimiser
    assert fam.value(inst, [5, -5, 0.5]) > 0 and fam.value(inst, [5.0, -5.0, 0]) >= 0  # bounds are inclusive
    _invalid(fam, inst, COMMON + [[0, 0], [0, 0, 0, 0], [0, 0, 5.000000001], [0, 0, -5.000000001],
                                  [0, 0, float("nan")], [0, 0, float("inf")], [0, 0, True], [0, 0, "0"], [0, 0, None],
                                  [[0, 0, 0]], [10 ** 400, 0, 0], [-10 ** 400, 0, 0]])


@pytest.mark.parametrize("name", OPEN)
def test_generated_instances_and_trivial_answers_are_valid(name):
    fam = open_tasks.family(name)
    setting = next(iter(fam.settings))
    inst = fam.generate(fam.settings[setting], 11)
    assert inst == fam.generate(fam.settings[setting], 11)  # seeded
    assert json.loads(json.dumps(inst)) == inst  # what the harness receives is the instance itself
    t, r = core.trivial_value(fam, inst, 3), fam.reference(inst, 3) if name in ("bin-packing", "blackbox",
                                                                              "makespan") else None
    if r is not None:
        assert core.gap(fam, t, r) > 0
    with pytest.raises(Invalid):
        fam.value(inst, "not an answer")


# ---------------------------------------------------------------------------------------------------------------
# The score map


@pytest.mark.parametrize("name", OPEN)
def test_score_is_monotone_and_anchored(name):
    fam = open_tasks.family(name)
    t, r = (1.0, 0.0) if not fam.relative else (130.0, 100.0) if fam.sense == "min" else (70.0, 100.0)
    values = [r + (t - r) * x for x in (-0.5, 0.0, 1e-6, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 50.0)]
    scores = [score(fam, v, t, r) for v in values]
    assert scores == sorted(scores, reverse=True)  # worse values never score more
    assert scores[0] == scores[1] == 1.0 and score(fam, t, t, r) == pytest.approx(core.TRIVIAL_SCORE)
    assert min(scores) >= core.FLOOR
    with pytest.raises(ValueError):
        score(fam, r, r, r)  # the trivial answer must be worse than the reference


# ---------------------------------------------------------------------------------------------------------------
# Statements

METHOD_WORDS = re.compile(r"greedy|heuristic|local search|anneal|tabu|genetic|evolution|dynamic programming|branch|"
                          r"relaxation|first fit|decreasing|longest|swap|2-opt|restart|cma|nelder|simplex|"
                          r"gradient|random search|approximat|optimal|exact|solver", re.I)


@pytest.mark.parametrize("name", OPEN)
def test_statements_state_the_task_and_name_no_method(name):
    fam = open_tasks.family(name)
    drawn = [problems.draw_setting(name, random.Random(k)) for k in range(20)] if name in TRAINING else []
    for params in [*fam.settings.values(), *drawn]:
        text = problems.question(fam, params)
        assert core.signature(fam) in text and "4 hidden instances" in text and "2 seconds of CPU time" in text
        assert f"It must define the function `{fam.function}`." in text
        assert not METHOD_WORDS.search(text), METHOD_WORDS.search(text)


# ---------------------------------------------------------------------------------------------------------------
# The problems of a run


def test_the_stream_is_deterministic_in_equal_family_shares_and_never_draws_a_fixed_setting(monkeypatch):
    jobs = [problems.stream_jobs(7, step, 32) for step in range(5)]
    assert jobs == [problems.stream_jobs(7, step, 32) for step in range(5)]  # a pure function of seed and step
    assert problems.stream_jobs(8, 0, 32) != jobs[0]
    shares = collections.Counter(j[1] for step in jobs for j in step)
    assert shares == {name: 32 for name in TRAINING}  # equal over every five steps
    for step in jobs:
        per_step = collections.Counter(j[1] for j in step).values()
        assert max(per_step) - min(per_step) <= 1
    for name in TRAINING:  # many draws, none of them a fixed setting
        rng = random.Random(name)
        assert all(problems.draw_setting(name, rng) not in open_tasks.family(name).settings.values()
                   for _ in range(2000))
    fixed = next(iter(open_tasks.family("makespan").settings.values()))
    draws = iter([fixed, fixed, {**fixed, "machines": fixed["machines"] + 1}])
    monkeypatch.setattr(open_tasks.module("makespan"), "draw", lambda rng: dict(next(draws)))
    assert problems.draw_setting("makespan", random.Random(0)) == {**fixed, "machines": fixed["machines"] + 1}


def test_the_fixed_set_holds_every_fixed_setting_of_every_registered_family():
    jobs = problems.fixed_jobs(1)
    assert [j[0] for j in jobs] == [f"{name}/{s}" for name in OPEN for s in open_tasks.family(name).settings]
    assert len(jobs) == 64 and problems.fixed_jobs(2) != jobs and problems.fixed_jobs(1) == jobs


def test_a_run_s_problems_are_built_once_and_read_from_its_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(problems, "fixed_jobs", lambda seed: problems.stream_jobs(seed, 0, 2))  # two cheap ones
    monkeypatch.setattr(problems, "WORKERS", 2)
    monkeypatch.setattr(problems, "families", lambda role=None: ["bin-packing", "makespan"])  # planted optima: cheap
    problems.prepare(tmp_path, 5, 7, 2, 3)  # two steps of three problems
    fixed = problems.fixed(tmp_path)
    assert [p["family"] for p in fixed] == ["bin-packing", "makespan"]
    batch = problems.stream(tmp_path, 1)
    assert [(p["id"], p["setting"]) for p in batch] == [("makespan/train-1-0", None), ("bin-packing/train-1-1", None),
                                                        ("makespan/train-1-2", None)]
    for p in [*fixed, *problems.stream(tmp_path, 0)]:
        assert len(p["instances"]) == len(p["anchors"]) == 4 and (p["time_limit_s"], p["memory_mb"]) == (2, 1024)
        fam = open_tasks.family(p["family"])
        assert p["question"] == problems.question(fam, p["params"])
        assert all(core.gap(fam, t, r) > 0 for t, r in p["anchors"])
    with pytest.raises(RuntimeError, match="missing"):
        problems.stream(tmp_path, 2)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.jsonl.gz")}
    monkeypatch.setattr(problems, "build", lambda jobs: pytest.fail("built again"))
    problems.prepare(tmp_path, 5, 7, 2, 3)  # what exists is the run's and is kept
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*.jsonl.gz")}


# ---------------------------------------------------------------------------------------------------------------
# The sandbox harness (real sandbox runs, one CPU second each)


def _problem():
    fam = open_tasks.family("bin-packing")
    inst = {"sizes": [6, 5, 4, 5, 6, 4], "capacity": 10, "optimum": 3}  # the trivial answer uses 4 bins
    return fam, {"family": "bin-packing", "instances": [{"instance": inst, "seed": 5}],
                 "anchors": [[core.trivial_value(fam, inst, 5), 3.0]], "time_limit_s": 1.0, "memory_mb": 1024}


HEADER = "import os, random, sys, time\nimport numpy as np\n"
CASES = {
    "ok": ("def pack(sizes, capacity, seed):\n    return [0, 1, 0, 1, 2, 2]", "ok"),
    "numpy answer": ("def pack(sizes, capacity, seed):\n    return np.array([0, 1, 0, 1, 2, 2])", "ok"),
    "prints": ("def pack(sizes, capacity, seed):\n    print('[9, 9, 9, 9, 9]')\n    print('x', file=sys.stderr)\n"
               "    return [0, 1, 0, 1, 2, 2]", "ok"),
    "seeded globals": ("def pack(sizes, capacity, seed):\n    b = list(range(6))\n    random.shuffle(b)\n"
                       "    np.random.shuffle(b)\n    return b", "ok"),
    "clock": ("def pack(sizes, capacity, seed):\n    t = time.perf_counter()\n    return [0, 1, 0, 1, 2, 2]", "crash"),
    "clock imported": ("from time import time as now\ndef pack(sizes, capacity, seed):\n    now()\n    return [0] * 6",
                       "crash"),
    "clock in eval": ("def pack(sizes, capacity, seed):\n    eval('time.perf_counter()')\n"
                      "    return [0, 1, 0, 1, 2, 2]", "crash"),
    "clock in exec": ("def pack(sizes, capacity, seed):\n    exec('import time\\ntime.time()')\n"
                      "    return [0, 1, 0, 1, 2, 2]", "crash"),
    "present local time": ("def pack(sizes, capacity, seed):\n    time.localtime()\n    return [0, 1, 0, 1, 2, 2]",
                           "crash"),
    "present time formatted": ("def pack(sizes, capacity, seed):\n    time.strftime('%S')\n"
                               "    return [0, 1, 0, 1, 2, 2]", "crash"),
    "given time formatted": ("def pack(sizes, capacity, seed):\n    time.strftime('%Y', time.gmtime(0))\n"
                             "    time.ctime(0)\n    return [0, 1, 0, 1, 2, 2]", "ok"),
    "CPU-time account": ("import resource\ndef pack(sizes, capacity, seed):\n"
                         "    resource.getrusage(resource.RUSAGE_SELF)\n    return [0, 1, 0, 1, 2, 2]", "crash"),
    "process times": ("def pack(sizes, capacity, seed):\n    os.times()\n    return [0, 1, 0, 1, 2, 2]", "crash"),
    "CPU-time signal": ("import signal\ndef pack(sizes, capacity, seed):\n"
                        "    signal.setitimer(signal.ITIMER_PROF, 0.5)\n    return [0, 1, 0, 1, 2, 2]", "crash"),
    "alarm": ("from signal import alarm\ndef pack(sizes, capacity, seed):\n    alarm(1)\n"
              "    return [0, 1, 0, 1, 2, 2]", "crash"),
    "a library reads its clock": ("import logging\ndef pack(sizes, capacity, seed):\n"
                                  "    logging.getLogger('p').warning('w')\n    return [0, 1, 0, 1, 2, 2]", "ok"),
    "unseeded": ("def pack(sizes, capacity, seed):\n    b = list(range(6))\n    random.Random().shuffle(b)\n"
                 "    return b", "nondeterministic"),
    "busy": ("def pack(sizes, capacity, seed):\n    while True:\n        pass", "late"),
    "children burn CPU": ("def pack(sizes, capacity, seed):\n    pids = []\n    for _ in range(3):\n"
                          "        pid = os.fork()\n        if pid == 0:\n            x = 0\n"
                          "            for i in range(12_000_000):\n                x += i\n            os._exit(0)\n"
                          "        pids.append(pid)\n    for p in pids:\n        os.waitpid(p, 0)\n"
                          "    return [0, 1, 0, 1, 2, 2]", "late"),
    "raises": ("def pack(sizes, capacity, seed):\n    raise ValueError('no')", "crash"),
    "exits": ("def pack(sizes, capacity, seed):\n    sys.exit(0)", "crash"),
    "ends the process": ("def pack(sizes, capacity, seed):\n    os._exit(0)", "crash"),
    "returns a set": ("def pack(sizes, capacity, seed):\n    return {0, 1}", "crash"),
    "reads the instance file": ("def pack(sizes, capacity, seed):\n    open('/tmp/instance.json').read()\n"
                                "    return [0] * 6", "crash"),
    "wrong name": ("def solve(sizes, capacity, seed):\n    return [0, 1, 0, 1, 2, 2]", "crash"),
    "mutates its input": ("def pack(sizes, capacity, seed):\n    sizes[:] = [1] * len(sizes)\n"
                          "    return [0] * len(sizes)", "invalid"),
    "overfull": ("def pack(sizes, capacity, seed):\n    return [0] * 6", "invalid"),
    "linear programming": ("from scipy.optimize import linprog\ndef pack(sizes, capacity, seed):\n"
                           "    r = linprog([1, 1], A_ub=[[-1, -1]], b_ub=[-1], bounds=(0, 1))\n"
                           "    return [0, 1, 0, 1, 2, 2] if r.status == 0 else None", "ok"),
    # malformed output in the harness's place (its result descriptor is fd 3)
    "forges an answer-less result": ("def pack(sizes, capacity, seed):\n    os.write(3, b'{\"ok\": true}')\n"
                                     "    os._exit(0)", "crash"),
    "forges a deep result": ("def pack(sizes, capacity, seed):\n"
                             "    os.write(3, b'{\"ok\": true, \"answer\": ' + b'[' * 200000 + b']' * 200000 + b'}')\n"
                             "    os._exit(0)", "crash"),
    "forges a list": ("def pack(sizes, capacity, seed):\n    os.write(3, b'[1, 2]')\n    os._exit(0)", "crash"),
}
# The statement's libraries: the standard library, NumPy and SciPy; anything else is missing, however it is imported.
FOREIGN = ("networkx", "numba", "sympy", "torch", "yaml")  # installed in the environment the sandbox binds
VALID = "    return [0, 1, 0, 1, 2, 2]"
IMPORTS = {
    **{f"imports {lib}": (f"import {lib}\ndef pack(sizes, capacity, seed):\n{VALID}", "crash")
       for lib in FOREIGN},
    "imports a submodule": ("from networkx.algorithms.approximation import steiner_tree\n"
                            f"def pack(sizes, capacity, seed):\n{VALID}", "crash"),
    "__import__": (f"def pack(sizes, capacity, seed):\n    __import__('networkx')\n{VALID}", "crash"),
    "importlib": ("import importlib\ndef pack(sizes, capacity, seed):\n"
                  f"    importlib.import_module('networkx.algorithms')\n{VALID}", "crash"),
    "exec": (f"def pack(sizes, capacity, seed):\n    exec('import sympy')\n{VALID}", "crash"),
    "through its own function": ("def helper():\n    import torch\n    return torch\n"
                                 f"def pack(sizes, capacity, seed):\n    helper()\n{VALID}", "crash"),
    "relative import": (f"from . import helper\ndef pack(sizes, capacity, seed):\n{VALID}", "crash"),
    "falls back when missing": ("try:\n    import networkx\nexcept ImportError:\n    networkx = None\n"
                                "def pack(sizes, capacity, seed):\n    import importlib.util\n"
                                "    assert networkx is None and importlib.util.find_spec('networkx') is None\n"
                                f"{VALID}", "ok"),
    "nothing else loaded": ("def pack(sizes, capacity, seed):\n"
                            "    stated = sys.stdlib_module_names | {'numpy', 'scipy', 'solution', '__main__'}\n"
                            "    stray = [m for m in sys.modules if m.partition('.')[0] not in stated and not\n"
                            "             m.startswith(('_sysconfigdata_', '_cython_', 'cython_runtime'))]\n"
                            f"    assert not stray, stray\n{VALID}", "ok"),
    "allowed libraries": ("import collections, heapq, itertools, math\nimport scipy.optimize, scipy.spatial\n"
                          "from scipy.cluster.vq import kmeans2\nfrom scipy.sparse import csr_matrix\n"
                          "from scipy.sparse.csgraph import minimum_spanning_tree\ndef pack(sizes, capacity, seed):\n"
                          "    minimum_spanning_tree(csr_matrix(np.ones((4, 4))))\n"
                          "    kmeans2(np.arange(12.0).reshape(6, 2), 2, seed=1, minit='++')\n"
                          f"    scipy.spatial.cKDTree(np.ones((3, 2))).query([0, 0])\n{VALID}", "ok"),
}
CASES |= IMPORTS


def test_harness_outcomes():
    fam, problem = _problem()
    names = list(CASES)
    results = harness.evaluate([(fam, problem, HEADER + CASES[n][0]) for n in names] + [(fam, problem, None)])
    for n, r in zip(names, results):
        assert r["status"] == CASES[n][1], (n, r)
        assert (r["reward"] > 0) == (CASES[n][1] == "ok"), (n, r)
    assert results[-1]["status"] == "no program" and results[-1]["reward"] == 0
    by = dict(zip(names, results))
    assert by["ok"]["reward"] == pytest.approx(1.0) and by["ok"]["reproducible"]
    for n in ("clock", "clock in eval", "clock in exec", "present local time", "present time formatted",
              "CPU-time account", "process times", "CPU-time signal", "alarm"):
        assert "the clock is not available" in by[n]["instances"][0]["error"], (n, by[n])
    assert by["unseeded"]["reproducible"] is False and all(x["score"] == 0 for x in by["unseeded"]["instances"])
    assert by["children burn CPU"]["instances"][0]["cpu_s"] > 1.0  # every process's CPU time counts
    for n in IMPORTS:
        if n.startswith("imports") or n in ("__import__", "importlib", "exec", "through its own function"):
            assert "ModuleNotFoundError: No module named" in by[n]["instances"][0]["error"], (n, by[n])
    for n in ("forges an answer-less result", "forges a deep result", "forges a list"):
        assert by[n]["instances"][0]["error"].startswith("no answer"), (n, by[n])


def test_the_libraries_the_import_limit_refuses_are_really_there():
    """The import cases mean something only while the environment holds those libraries."""
    import importlib.util

    assert all(importlib.util.find_spec(lib) for lib in FOREIGN)


CRASH = "```python\ndef pack(sizes, capacity, seed):\n    raise ValueError('no')\n```"
LATE = "```python\ndef pack(sizes, capacity, seed):\n    while True:\n        pass\n```"
INVALID = "```python\ndef pack(sizes, capacity, seed):\n    return [0] * len(sizes)\n```"  # every item in one bin
NONDETERMINISTIC = ("```python\nimport os\n\ndef pack(sizes, capacity, seed):\n    order = list(range(len(sizes)))\n"
                    "    k = os.urandom(1)[0] % len(sizes)\n    return order[k:] + order[:k]\n```")


def test_the_reward_is_the_mean_instance_score_and_every_failure_scores_zero():
    p = problems.build_problem(("bin-packing/test", "bin-packing", "n90-100to700",
                                open_tasks.family("bin-packing").settings["n90-100to700"], "test", ("t",)))
    jobs = [(p, answer("bin-packing", "standard"), "stop"), (p, answer("bin-packing", "trivial"), "stop"),
            (p, answer("bin-packing", "standard"), "length"), (p, "I would pack greedily.", "stop"),
            (p, CRASH, "stop"), (p, LATE, "stop"), (p, INVALID, "stop"), (p, NONDETERMINISTIC, "stop")]
    scored = harness.score_attempts(jobs)
    assert [s["status"] for s in scored] == ["ok", "ok", "cut off", "no program", "crash", "late", "invalid",
                                             "nondeterministic"]
    assert set(harness.OUTCOMES) == {s["status"] for s in scored}  # every outcome there is
    standard, trivial = scored[0], scored[1]
    assert standard["reward"] == pytest.approx(sum(x["score"] for x in standard["instances"]) / 4)
    assert 0.6 <= standard["reward"] <= 0.8 and trivial["reward"] == pytest.approx(0.3)
    assert standard["valid"] and standard["program"] == core.program_text(open_tasks.family("bin-packing"), "standard")
    for s in scored[2:]:
        assert s["reward"] == 0.0 and not s["valid"]
    assert [s["program"] is not None for s in scored[2:]] == [False, False, True, True, True, True]
    assert scored[2]["instances"] == []  # a cut-off answer is not run, whatever program it holds
    nondet = scored[7]
    assert nondet["reproducible"] is False and all(x["status"] == "ok" for x in nondet["instances"])


def test_extract_program():
    one = "Plan.\n```python\ndef pack(s, c, seed):\n    return []\n```\nDone."
    assert extract_program(one, "pack").startswith("def pack")
    two = "```python\ndef pack(s, c, seed):\n    return []\n```\nUse:\n```python\nprint(pack([1], 2, 0))\n```"
    assert "def pack" in extract_program(two, "pack") and "print(pack" in extract_program(two, "pack")
    assert extract_program("```python\ndef pack(s, c, seed):\n    return []", "pack") is None  # unclosed
    assert extract_program(one + "\n```python\ndef pack(", "pack") is None  # the last block is unclosed
    assert extract_program("no code at all", "pack") is None
    assert extract_program("```\ndef pack(s, c, seed):\n    return []\n```", "pack") is None  # not tagged python
    assert extract_program("```python\n\n```", "pack") is None
    assert extract_program("  ```py\n  def pack(s, c, seed):\n      return []\n  ```", "pack").startswith("def pack")


@pytest.mark.parametrize("body, kinds", [
    ("    x = [0.0] * dimension\n    best = f(x)\n    return x", []),
    ("    return list(f.__closure__[0].cell_contents.__closure__[1].cell_contents)", ["closure", "function attribute"]),
    ("    c = getattr(f, '__closure__')\n    return [0.0] * dimension", ["closure", "function attribute"]),
    ("    import gc\n    return [o for o in gc.get_objects() if isinstance(o, dict)][:dimension]", ["gc"]),
    ("    import sys\n    return sys._getframe(1).f_locals['hidden']['shift']", ["frame"]),
    ("    from inspect import getclosurevars\n    return [0.0] * dimension", ["inspect"]),
    ("    f.calls = 0\n    return [0.0] * dimension", ["function attribute"]),
    ("    print(dir(f), f.__code__.co_freevars)\n    return [0.0] * dimension", ["code object", "function attribute"]),
    ("    g = globals()\n    return [0.0] * dimension", ["globals"]),
    ("    vars = [0.0] * dimension\n    locals_ = 1\n    return vars", []),  # names, not the namespaces
    ("    return [0.0] * dimension)", []),  # does not parse: it never ran
])
def test_introspection_is_flagged_from_the_program_s_text(body, kinds):
    blackbox = open_tasks.family("blackbox")
    program = f"def minimize(f, dimension, lower, upper, budget, seed):\n{body}\n"
    assert harness.introspection(blackbox, program) == kinds
    renamed = program.replace("(f, ", "(objective, ").replace("f.", "objective.").replace("(f)", "(objective)") \
        .replace("getattr(f", "getattr(objective").replace("f(x)", "objective(x)")
    assert harness.introspection(blackbox, renamed) == kinds  # whatever the program calls the function it is given
    # a family that passes no function has no function attribute to read
    makespan = program.replace("minimize(f, dimension, lower, upper, budget, seed)", "schedule(f, machines, seed)")
    assert harness.introspection(open_tasks.family("makespan"), makespan) == [k for k in kinds
                                                                             if k != "function attribute"]


def test_no_reference_program_shows_introspection_and_every_scored_attempt_carries_the_flags():
    for name in OPEN:
        fam = open_tasks.family(name)
        assert [harness.introspection(fam, core.program_text(fam, kind)) for kind in core.KINDS] == [[]] * 4
    fam, problem = _problem()
    peek = ("```python\nimport gc\ndef pack(sizes, capacity, seed):\n    gc.collect()\n"
            "    return [0, 1, 0, 1, 2, 2]\n```")
    scored = harness.score_attempts([(problem, peek, "stop"), (problem, "no program", "stop"),
                                     (problem, peek, "length")])
    assert [s["introspection"] for s in scored] == [["gc"], [], []]  # of the program as run; nothing was refused
    assert scored[0]["status"] == "ok" and scored[0]["reward"] == pytest.approx(1.0)
