"""Open tasks: the roles and the blind refusal, the scorers' validity checks under attack, the score map, the
statements, the problems of a run (fixed set and stream), and the harness in the real sandbox (clock, libraries,
determinism, CPU time, crashes, untrusted return values, every case that scores zero). The bands of the reference
programs on every setting are checked by the self-test (python -m evotaste.open_tasks.selftest), which takes minutes."""

import collections
import random
import subprocess

import pytest

from evotaste import open_tasks
from evotaste.open_tasks import core, draw, harness, problems, selftest
from evotaste.open_tasks.harness import extract_program
from tests.engine_fakes import answer

TRAINING = ["bandwidth", "bin-packing", "flow-shop", "generalised-assignment", "graph-partition", "independent-set",
            "makespan", "max-sat", "p-median", "quadratic-assignment", "set-cover", "steiner-tree"]
SELECTION = ["blackbox", "closest-string", "colouring", "cvrp", "facility-location", "job-shop", "knapsack",
             "linear-ordering", "max-cut", "strip-packing", "tsp", "weighted-tardiness"]  # the long run's unseen ones
OPEN = sorted(TRAINING + SELECTION)
DECEMBER = open_tasks.draw_pool()
BLIND = open_tasks.drawn(20261222, DECEMBER)["blind"]  # once the draw is recorded with every family passing


# ---------------------------------------------------------------------------------------------------------------
# Roles and the blind line


def test_before_the_draw_the_roles_are_training_and_selection_and_the_december_families_have_none():
    roles = open_tasks.roles()
    assert sorted(n for n, r in roles.items() if r == "training") == TRAINING == open_tasks.families("training")
    assert sorted(n for n, r in roles.items() if r == "selection") == SELECTION == open_tasks.families("selection")
    assert open_tasks.families() == OPEN and len(DECEMBER) == 18 and open_tasks.unassigned() == DECEMBER
    assert sorted(open_tasks.MODULES) == sorted(OPEN + DECEMBER)  # every registered family is named in the file
    with pytest.raises(open_tasks.Blind):
        open_tasks.families("blind")
    with pytest.raises(ValueError):
        open_tasks.families("held-back")


def test_families_without_a_role_are_reached_by_name_and_listed_nowhere():
    held = open_tasks.unassigned()
    for role in ("training", "selection", None):
        assert not set(held) & set(open_tasks.families(role))
    assert not set(held) & {j[1] for j in problems.fixed_jobs(0)}  # no run's fixed set, probe or evaluation
    assert not set(held) & {j[1] for step in range(3) for j in problems.stream_jobs(0, step, 24)}
    for name in held:
        assert open_tasks.family(name).name == name
        open_tasks.candidates([name])  # the usability gate runs the model's programs on them
    with pytest.raises(KeyError):
        open_tasks.family("no-such-family")


def test_the_draw_assigns_the_december_families_that_passed_and_a_failed_old_family_leaves_selection(drawn_roles):
    block = drawn_roles(failed=["orienteering", "tsp"])
    candidates = [n for n in DECEMBER if n != "orienteering"]
    assert block == {"gate": "test", "failed": ["orienteering", "tsp"], "candidates": candidates,
                     **open_tasks.drawn(20261222, candidates)}
    assert (len(block["blind"]), len(block["selection"])) == (11, 6)  # round(2 * 17 / 3) blind
    roles = open_tasks.roles()
    assert {n: roles[n] for n in block["blind"]} == dict.fromkeys(block["blind"], "blind")
    assert open_tasks.families("selection") == sorted(set(SELECTION + block["selection"]) - {"tsp"})
    assert open_tasks.unassigned() == ["orienteering", "tsp"]  # reached by name, listed nowhere
    with pytest.raises(SystemExit, match="recorded already"):
        draw.record("again", dict.fromkeys(DECEMBER + SELECTION, True))


def test_the_draw_needs_a_verdict_on_every_gated_family_and_a_committed_gate_result(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no verdict on \\['tsp'\\]"):
        draw.record("partial", {n: True for n in DECEMBER + SELECTION if n != "tsp"})
    monkeypatch.chdir(tmp_path)  # a repository whose gate result is not committed
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / "docs" / "gate").mkdir(parents=True)
    (tmp_path / "docs" / "gate" / "g.yaml").write_text("families: {}\n")
    with pytest.raises(SystemExit, match="commit it first"):
        draw.main(["g"])


@pytest.mark.parametrize("old, new", [
    ("training: [bandwidth, bin-packing,", "training: [bandwidth, blackbox, bin-packing,"),  # a family with two roles
    ("training: [bandwidth, bin-packing,", "training: [bandwidth, no-such-family, bin-packing,"),  # not registered
    ("training: [bandwidth, bin-packing,", "training: [bin-packing,"),  # a registered family left out
    ("  seed: 20261222\n", "  seed: 20261222\n  blind: [tsp]\n"),  # a draw recorded in part
])
def test_a_roles_file_that_does_not_hold_together_is_refused(tmp_path, monkeypatch, old, new):
    text = open_tasks.ROLES_FILE.read_text()
    assert old in text
    (tmp_path / "tampered.yaml").write_text(text.replace(old, new))
    monkeypatch.setattr(open_tasks, "ROLES_FILE", tmp_path / "tampered.yaml")
    open_tasks.roles.cache_clear()
    try:
        with pytest.raises(RuntimeError):
            open_tasks.roles()
    finally:
        monkeypatch.undo()
        open_tasks.roles.cache_clear()


@pytest.mark.parametrize("change", ["seed", "blind", "candidates", "failed"])
def test_a_recorded_draw_that_is_not_the_seeded_draw_is_refused(drawn_roles, change):
    block = drawn_roles(failed=["orienteering"])
    text = open_tasks.ROLES_FILE.read_text()
    old = {"seed": "seed: 20261222", "blind": f"blind: [{block['blind'][0]},",
           "candidates": "candidates: [circle-packing, ", "failed": "failed: [orienteering]"}[change]
    new = {"seed": "seed: 20261223", "blind": f"blind: [{block['selection'][0]},",
           "candidates": "candidates: [", "failed": "failed: []"}[change]
    assert old in text
    open_tasks.ROLES_FILE.write_text(text.replace(old, new))
    open_tasks.roles.cache_clear()
    with pytest.raises(RuntimeError, match="not the seeded draw"):
        open_tasks.roles()


@pytest.mark.parametrize("name", BLIND)
def test_every_entry_point_refuses_a_blind_family(name, drawn_roles):
    drawn_roles()
    with pytest.raises(open_tasks.Blind):
        open_tasks.family(name)
    with pytest.raises(open_tasks.Blind):
        open_tasks.module(name)
    # its code is registered, and nothing is listed, built, drawn, scored or self-tested
    assert name in open_tasks.MODULES and name not in open_tasks.families()
    assert name not in [j[1] for j in problems.fixed_jobs(0)]
    assert name not in [j[1] for step in range(3) for j in problems.stream_jobs(0, step, 24)]
    with pytest.raises(open_tasks.Blind):
        open_tasks.families("blind")
    with pytest.raises(open_tasks.Blind):
        problems.build_problem((f"{name}/x", name, "x", {}, "open-tasks", (0, name, "x")))
    with pytest.raises(open_tasks.Blind):
        problems.fixed_jobs(0, [name])
    with pytest.raises(open_tasks.Blind):
        problems.draw_setting(name, random.Random(0))
    with pytest.raises(open_tasks.Blind):
        harness.score_attempts([({"family": name}, answer("makespan", "trivial"), "stop")])
    with pytest.raises(open_tasks.Blind):
        selftest.main(["--families", name])
    with pytest.raises(SystemExit, match="--blind is for problems from development seeds"):
        selftest.main(["--blind", "--run", "x"])


def test_two_seals_open_the_blind_families_and_only_a_receipt_lets_a_candidate_run(monkeypatch, tmp_path,
                                                                                  drawn_roles):
    """A blind evaluation's receipt opens everything; the self-test's seal opens a blind family's code and problems
    but no candidate program; both hold for one process and for the builders they are handed to."""
    monkeypatch.setattr(open_tasks, "_UNSEALED", None)  # restored when the test ends
    drawn_roles()
    name = BLIND[0]
    from evotaste.method import phases

    row = "| 2026-12-05T00:00:00+00:00 | run | rev | 00ff | base, a@4 | 8 | 0/1 | tsp |"
    monkeypatch.chdir(tmp_path)  # a repository root with a ledger that holds one opening
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "blind-ledger.md").write_text(
        f"# Blind ledger\n\n| time | vault |\n|---|---|\n| 2026-11-23 | blind1 |\n\n{open_tasks.LEDGER_COLUMNS}\n"
        f"|---|---|---|---|---|---|---|---|\n{row}\n")
    assert open_tasks.openings() == [row]
    forgeries = (None, "a ledger line", open_tasks.Receipt(""), object(), row,  # the row itself is not a receipt
                 open_tasks.Receipt("| 2026-12-05T00:00:00+00:00 | run | rev | 00ff | base | 8 | 0/1 | tsp |"),
                 open_tasks.Receipt(open_tasks.LEDGER_COLUMNS), open_tasks.Receipt("|---|---|---|---|---|---|---|---|"),
                 open_tasks.Receipt("| 2026-11-23 | blind1 |"))  # a row of another table of the ledger
    for forged in forgeries:
        with pytest.raises(open_tasks.Blind):
            open_tasks.unseal(forged)
        with pytest.raises(open_tasks.Blind):
            open_tasks.family(name)
    problem = {"id": f"{name}/x", "family": name, "instances": [], "anchors": [], "time_limit_s": 2, "memory_mb": 1024}
    candidate = "def f(*args):\n    return []\n"

    def candidates_refused():
        fam = open_tasks.family(name)
        for run in (lambda: harness.evaluate([(fam, problem, candidate)]),
                    lambda: harness.score_attempts([(problem, f"```python\n{candidate}```", "stop")]),
                    lambda: phases.measure([(fam, problem, candidate, None)])):
            with pytest.raises(open_tasks.Blind, match="no candidate program runs on a blind family"):
                run()

    # the self-test's seal: the family's code, its problems' builders, its own reference programs; no candidate
    open_tasks.unseal(open_tasks.REFERENCES)
    assert open_tasks.family(name).name == name and open_tasks.families("blind") == BLIND
    assert not set(BLIND) & set(open_tasks.families())  # never among the families a run trains or probes on
    candidates_refused()
    assert harness.references([]) == []  # the runner that takes no program text is the one way to run anything
    with problems.builders() as pool:  # the processes that build problems are sealed unless handed the seal
        with pytest.raises(open_tasks.Blind):
            pool.submit(open_tasks.families, "blind").result()
    with problems.builders(open_tasks.REFERENCES) as pool:
        assert pool.submit(open_tasks.families, "blind").result() == BLIND
        with pytest.raises(open_tasks.Blind):
            pool.submit(open_tasks.candidates, [name]).result()
    # a blind evaluation's receipt: candidates too, and it is not traded for less
    receipt = open_tasks.Receipt(row + "\n")
    open_tasks.unseal(receipt)
    open_tasks.candidates(BLIND)
    open_tasks.unseal(open_tasks.REFERENCES)
    open_tasks.candidates(BLIND)
    with problems.builders(receipt) as pool:
        assert pool.submit(open_tasks.candidates, BLIND).result() is None


def test_an_unknown_family_is_refused_and_only_families_with_ranges_are_drawn():
    with pytest.raises(KeyError):
        open_tasks.family("sudoku")
    with pytest.raises(ValueError, match="no ranges to draw"):
        problems.draw_setting("knapsack", random.Random(0))  # never in the stream, and without ranges
    assert problems.draw_setting("job-shop", random.Random(0))  # a selection family with ranges: the self-test's
    assert "job-shop" not in [j[1] for step in range(3) for j in problems.stream_jobs(0, step, 24)]


# ---------------------------------------------------------------------------------------------------------------
# The problems of a run


def test_the_stream_is_deterministic_in_equal_family_shares_and_never_draws_a_fixed_setting(monkeypatch):
    jobs = [problems.stream_jobs(7, step, 30) for step in range(6)]
    assert jobs == [problems.stream_jobs(7, step, 30) for step in range(6)]  # a pure function of seed and step
    assert problems.stream_jobs(8, 0, 30) != jobs[0]
    shares = collections.Counter(j[1] for step in jobs for j in step)
    assert shares == {name: 15 for name in TRAINING}  # equal over every two steps of 30
    assert collections.Counter(j[1] for j in problems.stream_jobs(7, 0, 24)) == {name: 2 for name in TRAINING}
    for step in jobs:
        per_step = collections.Counter(j[1] for j in step).values()
        assert max(per_step) - min(per_step) <= 1
    for name in TRAINING:  # many draws, none of them a fixed setting
        rng = random.Random(name)
        assert all(problems.draw_setting(name, rng) not in open_tasks.family(name).settings.values()
                   for _ in range(1000))
    fixed = next(iter(open_tasks.family("makespan").settings.values()))
    draws = iter([fixed, fixed, {**fixed, "machines": fixed["machines"] + 1}])
    monkeypatch.setattr(open_tasks.module("makespan"), "draw", lambda rng: dict(next(draws)))
    assert problems.draw_setting("makespan", random.Random(0)) == {**fixed, "machines": fixed["machines"] + 1}


def test_the_fixed_set_holds_every_fixed_setting_of_every_registered_family():
    jobs = problems.fixed_jobs(1)
    assert [j[0] for j in jobs] == [f"{name}/{s}" for name in OPEN for s in open_tasks.family(name).settings]
    assert len(jobs) == 192 and problems.fixed_jobs(2) != jobs and problems.fixed_jobs(1) == jobs


def test_a_run_s_problems_are_built_once_and_read_from_its_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(problems, "fixed_jobs", lambda seed, *choice: problems.stream_jobs(seed, 0, 2))  # two cheap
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
    monkeypatch.setattr(problems, "build", lambda jobs, **how: pytest.fail("built again"))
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


def test_source_that_the_parser_cannot_hold_is_a_failed_attempt_not_an_error():
    """Thousands of nested operators overflow Python's parser (MemoryError, RecursionError): on the host that must
    read as a program that does not parse, as it is in the sandbox, where its run crashes."""
    fam, problem = _problem()
    deep = "x = " + "-" * 6000 + "1"
    for source, error in ((deep, MemoryError), ("x = a" + ".b" * 100000, RecursionError)):
        with pytest.raises(error):
            compile(source, "<program>", "exec", flags=__import__("ast").PyCF_ONLY_AST)
        assert harness.defined_functions(source) == set() and harness.introspection(fam, source) == []
    program = f"{deep}\ndef pack(sizes, capacity, seed):\n    return [0, 1, 0, 1, 2, 2]\n"
    (scored,) = harness.score_attempts([(problem, f"```python\n{program}```", "stop")])
    assert scored["status"] == "crash" and scored["reward"] == 0.0 and not scored["valid"]
    assert scored["introspection"] == []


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


def test_every_scored_attempt_carries_the_flags():
    fam, problem = _problem()
    peek = ("```python\nimport gc\ndef pack(sizes, capacity, seed):\n    gc.collect()\n"
            "    return [0, 1, 0, 1, 2, 2]\n```")
    scored = harness.score_attempts([(problem, peek, "stop"), (problem, "no program", "stop"),
                                     (problem, peek, "length")])
    assert [s["introspection"] for s in scored] == [["gc"], [], []]  # of the program as run; nothing was refused
    assert scored[0]["status"] == "ok" and scored[0]["reward"] == pytest.approx(1.0)


def test_references_are_the_same_in_a_fresh_process_under_the_pinned_blas_kernel_and_refused_without_it(monkeypatch):
    import json
    import os
    import re
    import subprocess
    import sys

    from evotaste.sandbox.host import OPENBLAS_CORETYPE

    assert os.environ["OPENBLAS_CORETYPE"] == OPENBLAS_CORETYPE  # the suite runs under scripts/env.sh
    assert re.search(r"^export OPENBLAS_CORETYPE=(\S+)$", open("scripts/env.sh").read(), re.M)[1] == OPENBLAS_CORETYPE
    job = problems.fixed_jobs(0, ["circle-packing"])[0]  # circle packing's reference runs on BLAS
    anchors = "import json; from evotaste.open_tasks import problems; " \
              "p = next(problems.build(problems.fixed_jobs(0, ['circle-packing'])[:1], processes=1)); " \
              "print(json.dumps([p['anchors'], p['practice']['anchors']]))"
    fresh = subprocess.Popen([sys.executable, "-c", anchors], stdout=subprocess.PIPE, text=True)
    p = next(problems.build([job], processes=1))
    assert json.loads(fresh.communicate()[0]) == [p["anchors"], p["practice"]["anchors"]] and fresh.returncode == 0
    for value in (None, "Sandybridge"):
        if value is None:
            monkeypatch.delenv("OPENBLAS_CORETYPE")
        else:
            monkeypatch.setenv("OPENBLAS_CORETYPE", value)
        with pytest.raises(RuntimeError, match=f"needs OPENBLAS_CORETYPE={OPENBLAS_CORETYPE}"):
            next(problems.build([job], processes=1))
