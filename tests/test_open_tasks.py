"""Open tasks: the split and its refusal of held-back families, the scorers' validity checks under attack, the score
map, the statements, the sandbox harness (clock, determinism, CPU time, crashes, untrusted return values), program
extraction and the pair builder. The bands of the reference programs on every census problem are checked by the
self-test (python -m evotaste.open_tasks.selftest configs/open-tasks.yaml), which takes some minutes."""

import json
import math
import re

import pytest
import yaml

from evotaste import open_tasks
from evotaste.open_tasks import census, core
from evotaste.open_tasks.core import Invalid, score
from evotaste.open_tasks.harness import Runner, extract_program

OPEN = ("bin-packing", "blackbox", "knapsack", "makespan", "max-cut", "p-median", "set-cover", "steiner-tree")
HELD = ("colouring", "cvrp", "strip-packing", "tsp")


# ---------------------------------------------------------------------------------------------------------------
# The split


def test_the_recorded_split_is_the_seeded_draw():
    s = yaml.safe_load(open_tasks.SPLIT_FILE.read_text())
    assert open_tasks.draw(s["families"], s["seed"], s["held"]) == list(HELD) == s["held_back"]
    assert open_tasks.open_families() == OPEN
    assert open_tasks.draw(s["families"], s["seed"] + 1, s["held"]) != list(HELD)  # the seed decides


@pytest.mark.parametrize("name", HELD)
def test_every_entry_point_refuses_a_held_back_family(name, tmp_path):
    with pytest.raises(open_tasks.HeldBack):
        open_tasks.family(name)
    cfg = yaml.safe_load(open("configs/open-tasks.yaml"))
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg | {"families": [*cfg["families"], name]}))
    with pytest.raises(open_tasks.HeldBack):
        census.load_config(path)
    with pytest.raises(open_tasks.HeldBack):
        census.load_config("configs/open-tasks.yaml", "bin-packing," + name)


def test_unknown_family_is_refused():
    with pytest.raises(KeyError):
        open_tasks.family("sudoku")


# ---------------------------------------------------------------------------------------------------------------
# Validity under attack (answers reach the scorer as JSON values)

COMMON = [None, {"a": 1}, "0 1 2", 3, 2.5, True]  # not a list at all


def _invalid(fam, instance, answers):
    for answer in answers:
        with pytest.raises(Invalid):
            fam.value(instance, answer)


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
    for params in fam.settings.values():
        text = census.question(fam, params, 4, 2, 1024)
        assert core.signature(fam) in text and "4 hidden instances" in text and "2 seconds of CPU time" in text
        assert f"It must define the function `{fam.function}`." in text
        assert not METHOD_WORDS.search(text), METHOD_WORDS.search(text)


# ---------------------------------------------------------------------------------------------------------------
# The sandbox harness (real sandbox runs, one CPU second each)


@pytest.fixture(scope="module")
def runner():
    r = Runner(4, 1.0, 1024)
    yield r
    r.close()


def _problem():
    fam = open_tasks.family("bin-packing")
    inst = {"sizes": [6, 5, 4, 5, 6, 4], "capacity": 10, "optimum": 3}  # the trivial answer uses 4 bins
    return fam, {"instances": [{"instance": inst, "seed": 5}], "anchors": [[core.trivial_value(fam, inst, 5), 3.0]]}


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
VALID = "    return [0, 1, 0, 1, 2, 2]"
IMPORTS = {
    **{f"imports {lib}": (f"import {lib}\ndef pack(sizes, capacity, seed):\n{VALID}", "crash")
       for lib in ("networkx", "sklearn", "numba", "sympy", "torch")},
    "imports a submodule": ("from networkx.algorithms.approximation import steiner_tree\n"
                            f"def pack(sizes, capacity, seed):\n{VALID}", "crash"),
    "__import__": (f"def pack(sizes, capacity, seed):\n    __import__('networkx')\n{VALID}", "crash"),
    "importlib": ("import importlib\ndef pack(sizes, capacity, seed):\n"
                  f"    importlib.import_module('sklearn.cluster')\n{VALID}", "crash"),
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


def test_harness_outcomes(runner):
    fam, problem = _problem()
    names = list(CASES)
    results = runner.evaluate([(fam, problem, HEADER + CASES[n][0]) for n in names] + [(fam, problem, None)])
    for n, r in zip(names, results):
        assert r["status"] == CASES[n][1], (n, r)
        assert (r["score"] > 0) == (CASES[n][1] == "ok"), (n, r)
    assert results[-1]["status"] == "no program" and results[-1]["score"] == 0
    by = dict(zip(names, results))
    assert by["ok"]["score"] == pytest.approx(1.0) and by["ok"]["reproducible"]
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


# ---------------------------------------------------------------------------------------------------------------
# Reading finished stages made by earlier code


def test_reports_accept_only_listed_earlier_code(tmp_path, monkeypatch, caplog):
    from evotaste import method
    from evotaste.records import write_jsonl_gz

    cfg = {"name": "t", "families": ["makespan"], "seed": 1, "instances": 4, "time_limit_s": 2, "memory_mb": 1024}
    monkeypatch.setattr(census, "out_dir", lambda c: tmp_path)
    earlier = "0" * 64
    method.open_stage(tmp_path, census.manifest(cfg, "problems", None, census.codes() | {"problems": earlier}), 1, 1)
    write_jsonl_gz(method.chunk_path(method.stage_dir(tmp_path, "problems", None), 0), [{"id": "p"}])
    with pytest.raises(SystemExit):
        census.read_problems(cfg, report=True)  # an earlier version not listed
    monkeypatch.setitem(census.EARLIER, "problems", {earlier: "a test"})
    assert census.read_problems(cfg, report=True) == [{"id": "p"}] and "read as made by earlier code" in caplog.text
    with pytest.raises(SystemExit):
        census.read_problems(cfg)  # a stage's own read stays exact


# ---------------------------------------------------------------------------------------------------------------
# Program extraction and pairs


def test_extract_program():
    one = "Plan.\n```python\ndef pack(s, c, seed):\n    return []\n```\nDone."
    assert extract_program(one, "pack").startswith("def pack")
    two = "```python\ndef pack(s, c, seed):\n    return []\n```\nUse:\n```python\nprint(pack([1], 2, 0))\n```"
    assert "def pack" in extract_program(two, "pack") and "print(pack" in extract_program(two, "pack")
    assert extract_program("```python\ndef pack(s, c, seed):\n    return []", "pack") is None  # unclosed
    assert extract_program("no code at all", "pack") is None


def _attempt(label, problem, k, valid, score_, program="def f(x, seed):\n    return x\n"):
    return {"model": label, "problem": problem, "sample": k, "valid": valid, "score": score_, "program": program}


def test_pairs():
    greedy = "def f(x, seed):\n    return sorted(x)\n"
    search = "import random\ndef f(x, seed):\n    r = random.Random(seed)\n    while r.random() < 0.9:\n" \
             "        x = sorted(x)\n    return x\n"
    attempts = {
        "4b": {"a/1": [_attempt("4b", "a/1", k, k != 3, 0.5 + 0.01 * k, greedy if k < 6 else search)
                       for k in range(8)],
               "a/2": [_attempt("4b", "a/2", 0, True, 0.4)]},
        "27b": {"a/1": [_attempt("27b", "a/1", k, k >= 6, 0.9) for k in range(8)]},
    }
    pairs = census.build_pairs(["4b", "27b"], ["a/1", "a/2"], attempts, 1, 2, 3, [["4b", "27b"]])
    assert pairs == census.build_pairs(["4b", "27b"], ["a/1", "a/2"], attempts, 1, 2, 3, [["4b", "27b"]])
    kinds = {}
    for p in pairs:
        kinds.setdefault(p["kind"], []).append(p)
    spont = [p for p in kinds["spontaneous"] if p["a"]["model"] == "4b"]
    sides = [s["sample"] for p in spont for s in (p["a"], p["b"])]
    assert len(spont) == 2 and len(set(sides)) == 4 and 3 not in sides  # disjoint, valid attempts only
    assert len([p for p in kinds["spontaneous"] if p["a"]["model"] == "27b"]) == 1  # two valid attempts: one pair
    (bm,) = kinds["best-modal"]  # the 27b's two attempts tie, so its best is its modal one: no pair
    assert {bm["a"]["sample"], bm["b"]["sample"]} == {7, census.best_and_modal(attempts["4b"]["a/1"])[1]}
    assert census.best_and_modal(attempts["4b"]["a/1"])[1] < 6  # the modal attempt is one of the six greedy ones
    (cross,) = kinds["cross"]
    assert {(s["model"], s["sample"]) for s in (cross["a"], cross["b"])} == {("4b", 0), ("27b", 6)}
    assert len(kinds["repeat"]) == 3 and all(p["a"] == next(q for q in pairs if q["id"] == p["of"])["b"]
                                             for p in kinds["repeat"])
    assert all(p["domain"] == "a" for p in pairs)


def test_analysis_on_fabricated_records():
    """Every figure of the report from a fabricated census, and a few that can be counted by hand."""
    import random

    from evotaste.analysis import open_tasks as analysis

    rng = random.Random(3)
    problems = [{"id": f"{f}/s{k}", "family": f} for f in ("alpha", "beta") for k in range(3)]
    programs = ["def f(x, seed):\n    return sorted(x)\n",
                "import random\ndef f(x, seed):\n    r = random.Random(seed)\n    for _ in range(9):\n"
                "        r.shuffle(x)\n    return x\n"]
    statuses = ["ok"] * 5 + ["crash", "cut off", "invalid"]
    attempts = {}
    for label in ("4b", "27b"):
        attempts[label] = []
        for p in problems:
            for k in range(8):
                status = statuses[k] if label == "4b" else "ok"
                attempts[label].append({"problem": p["id"], "family": p["family"], "model": label, "sample": k,
                                        "status": status, "valid": status == "ok", "completion_tokens": 100 + k,
                                        "score": round(rng.uniform(0.5, 1.0), 3) if status == "ok" else 0.0,
                                        "program": programs[k % 2]})
    by = {lbl: {} for lbl in attempts}
    for lbl, rs in attempts.items():
        for r in rs:
            by[lbl].setdefault(r["problem"], []).append(r)
    pairs = census.build_pairs(["4b", "27b"], [p["id"] for p in problems], by, 1, 2, 4, [["4b", "27b"]])
    judged = [p | {"parsed": True, "relation": rng.choice(["same", "same", "variant", "different"]),
                   "approach_a": rng.choice(["Greedy by ratio, then swap local search", "Simulated annealing"]),
                   "approach_b": "Greedy first fit decreasing"} for p in pairs]
    cfg = {"pairs": {"subjects": ["4b", "27b"], "cross": [["4b", "27b"]]}, "name": "fake"}
    fg = analysis.figures(cfg, {"problems": problems, "attempts": attempts, "judged": judged}, 50)
    four = fg["attempts"]["4b"]["all"]
    assert four["attempts"] == 48 and four["ok"]["value"] == pytest.approx(5 / 8)
    assert four["crash"]["value"] == pytest.approx(1 / 8) and four["cut off"]["value"] == pytest.approx(1 / 8)
    assert fg["attempts"]["27b"]["alpha"]["ok"]["value"] == 1.0
    assert four["best_of_attempts"]["value"] >= four["mean_of_attempts"]["value"]
    spont = [p for p in judged if p["kind"] == "spontaneous" and p["a"]["model"] == "4b"]
    assert fg["variation"]["4b"]["all"]["pairs"] == len(spont) == 12  # two disjoint pairs of 5 valid, 6 problems
    assert fg["variation"]["4b"]["all"]["different"]["value"] == pytest.approx(
        sum(p["relation"] == "different" for p in spont) / 12, abs=1e-4)
    assert fg["best_modal"]["27b"]["all"]["problems"] == 6
    assert fg["cross"]["4b+27b"]["all"]["pairs"] == 6
    assert fg["judge"]["repeats"]["pairs"] == 4
    s = fg["strategies"]["alpha"]
    assert s["groups"]["greedy or constructive rule"] >= 1 and s["attempts"] == len(
        {(p[x]["model"], p["uid"], p[x]["sample"]) for p in judged if p["domain"] == "alpha" and p["kind"] != "repeat"
         for x in ("a", "b")})
    text = analysis.report(fg)
    assert "method variation" in text and "strategies seen" in text and "across models 4b and 27b" in text


@pytest.mark.parametrize("reply, ok", [
    ('{"approach_a": "greedy", "approach_b": "tabu", "relation": "different"}', True),
    ('{"approach_b": "tabu", "approach_a": "greedy", "relation": "different"}', False),
    ('{"approach_a": "", "approach_b": "tabu", "relation": "same"}', False),
    ('{"approach_a": "g", "approach_b": "t", "relation": "similar"}', False),
    ('```json\n{"approach_a": "g", "approach_b": "t", "relation": "same"}\n```', False),
])
def test_parse_verdict(reply, ok):
    assert (census.parse_verdict(reply) is not None) == ok
