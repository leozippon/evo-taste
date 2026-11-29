"""Open tasks in the engine (docs/dev/OPEN_TASKS_SPEC.md, WP-O2; notes in docs/dev/OPEN_TASKS_NOTES.md): the task kind,
its graded reward, the families' roles, the probe and evaluation set and the generated training stream.

  python -m evotaste.open_tasks.engine ranges [--per-family N] [--families F,G]   self-test of the parameter ranges

An open task (kind KIND) is a problem of an open family: the statement as the census builds it, the hidden instances
with the seed each is run with, and the anchors of the score. Its reward is the attempt's score (harness.assemble): the
mean instance score in [0, 1], 0 for an instance whose answer is invalid, late or a crash, and 0 in all for no program,
a cut-off answer or a program whose repeated run differs. Compliance means that a program was extracted. A task carries
its family's role (configs/open-tasks-roles.yaml) as its domain, so that every report by domain is a report by role.

Roles: the eight open families are split by a seeded draw into five training and three selection families. The
training stream draws from training families only; the probe and evaluation set is the census's 64 problems (eight
settings of every open family, with their fixed hidden instances), pinned by SHA-256. Held-back families have no role
and are refused by `family` everywhere.

Training stream: problem j of step t is of training family F[(t * per_step + j) mod 5] (families in equal shares), with
a parameter setting drawn from the family's ranges (DRAWS; never one of the census's settings) and fresh hidden
instances, all from seeds that depend on the run's seed, the step and j alone, so every member of a run sees the same
problems at a step. Their anchors cost CPU (the reference is often the strong program with eight times its search), so
`build_stream` computes the steps once, at prepare time, into the run directory, where every worker reads them.

Scoring runs the harness's sandbox runs SANDBOXES at a time per process (one Runner per time and memory limit, kept for
the process's life); a run that stays undecided raises (harness.Undecided) and fails the step.

This module must not change the files the census's manifests hash (census.PROBLEM_CODE, census.RUN_CODE): its finished
stages would refuse to be read. The parameter ranges live here for that reason.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import hashlib
import logging
import multiprocessing
import random
import sys
from pathlib import Path

import yaml

from evotaste.open_tasks import family, open_families
from evotaste.records import read_json, read_jsonl_gz, write_jsonl_gz
from evotaste.tasks import Score, Task, stable_seed

log = logging.getLogger("evotaste.open_tasks.engine")
KIND = "open-task"
ROLES_FILE = Path(__file__).resolve().parents[2] / "configs" / "open-tasks-roles.yaml"
SANDBOXES = 8  # sandbox runs at a time per process (the account's CPU quota is 32 for all its jobs)
STREAM_DIR = "open-tasks/stream"  # under the run directory


# ---------------------------------------------------------------------------------------------------------------
# Roles


def draw_roles(names, seed: int, selection: int) -> list[str]:
    """The selection families: a seeded sample of the sorted open families."""
    return sorted(random.Random(stable_seed("open-tasks-roles", seed)).sample(sorted(names), selection))


@functools.cache
def roles() -> dict[str, str]:
    """family -> "training" | "selection", as recorded in the roles file, refused unless the record is the seeded draw
    over exactly the open families."""
    r = yaml.safe_load(ROLES_FILE.read_text())
    opened = open_families()
    selection = draw_roles(opened, r["seed"], r["selection_count"])
    if r["selection"] != selection or r["training"] != sorted(set(opened) - set(selection)):
        raise RuntimeError(f"{ROLES_FILE}: the recorded roles are not the seeded draw ({selection} for selection)")
    return {name: "selection" if name in selection else "training" for name in opened}


def training_families() -> list[str]:
    return sorted(f for f, role in roles().items() if role == "training")


# ---------------------------------------------------------------------------------------------------------------
# Tasks and their scores


def task(problem: dict) -> Task:
    """The task of a problem (a census problem record, or a stream problem: the same fields) with its limits."""
    family(problem["family"])  # refuses a held-back family
    return Task(problem["id"], problem["family"], roles()[problem["family"]], KIND, problem["question"], problem,
                "code", None, problem["question"])


_RUNNERS: dict = {}


def _runner(limit_s: float, memory_mb: int):
    from evotaste.open_tasks.harness import Runner

    key = (limit_s, memory_mb)
    if key not in _RUNNERS:
        _RUNNERS[key] = Runner(SANDBOXES, limit_s, memory_mb)
    return _RUNNERS[key]


def score_open(jobs: list[tuple[Task, str, str]]) -> list[Score]:
    """Scores of (open task, completion text, finish reason) triples, all of them run in one batch. The reward is the
    attempt's score (0 for a cut-off answer, which is not run); `correct_any` is whether every instance was valid and
    the program reproducible; `extracted` is the program as run; `assessment` holds the harness's record (status,
    reproducibility, per instance status, value, score, CPU time and error, the repeat run). Raises
    harness.Undecided when a sandbox run stays undecided."""
    from evotaste.open_tasks.harness import extract_program

    programs = [None if finish != "stop" else extract_program(text, family(t.family).function)  # cut off: not run
                for t, text, finish in jobs]
    assessed: list[dict] = [{}] * len(jobs)
    by_limits: dict[tuple, list[int]] = {}
    for i, (t, _, _) in enumerate(jobs):
        by_limits.setdefault((t.gold["time_limit_s"], t.gold["memory_mb"]), []).append(i)
    for lim, idx in by_limits.items():
        for i, a in zip(idx, _runner(*lim).evaluate([(family(jobs[i][0].family), jobs[i][0].gold, programs[i])
                                                     for i in idx])):
            assessed[i] = a if jobs[i][2] == "stop" else {**a, "status": "cut off"}
    out = []
    for (t, _, finish), program, a in zip(jobs, programs, assessed):
        error = None if a["valid"] else next((f"{a['status']}: {x['error']}" for x in a["instances"] if x["error"]),
                                             a["status"])
        out.append(Score(float(a["score"]), bool(a["valid"]), program is not None, None, finish != "stop", program,
                         error, {k: a[k] for k in ("status", "reproducible", "instances", "repeat")}))
    return out


def versions() -> dict:
    """What an open-task run records of the code that scores it, by SHA-256: the harness and the sandbox (the census's
    RUN_CODE), the families with their reference programs (PROBLEM_CODE) and the roles file."""
    from evotaste.open_tasks.census import PROBLEM_CODE, RUN_CODE, code_sha

    return {"harness": code_sha(RUN_CODE), "families": code_sha(PROBLEM_CODE),
            "roles": hashlib.sha256(ROLES_FILE.read_bytes()).hexdigest()}


def summary_by_role(records: list[dict]) -> dict:
    """The share of valid programs by role, for summaries of open-task records (the mean score by role is their
    accuracy by domain)."""
    out = {}
    for role in sorted({r["domain"] for r in records}):
        rs = [r for r in records if r["domain"] == role]
        out[role] = sum(r["correct_any"] for r in rs) / len(rs)
    return {"valid_by_domain": out}


# ---------------------------------------------------------------------------------------------------------------
# The probe and evaluation set


def problems_manifest(path: str | Path) -> dict:
    """The census problems stage's manifest next to its records: the settings the problems were made under."""
    return read_json(Path(path).parent / "manifest.json")


def limits(manifest: dict) -> dict:
    """Instances per problem, and the CPU seconds and memory of a run (which a problem carries, as its statement)."""
    c = manifest["config"]
    return {"instances": c["instances"], "time_limit_s": c["time_limit_s"], "memory_mb": c["memory_mb"]}


def run_limits(lim: dict) -> dict:
    return {"time_limit_s": lim["time_limit_s"], "memory_mb": lim["memory_mb"]}


@functools.cache
def probe_problems(path: str, sha256: str) -> tuple[dict, ...]:
    """The census's problems (pinned by SHA-256), each with the limits its statement names: every problem of a family
    with a role, nothing of a held-back one."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path} does not have the pinned SHA-256 {sha256}")
    lim = limits(problems_manifest(path))
    problems = tuple({**p, **run_limits(lim)} for p in read_jsonl_gz(Path(path)))
    stray = sorted({p["family"] for p in problems} - set(roles()))
    if stray:
        raise ValueError(f"{path}: problems of families without a role: {stray}")
    if any(len(p["instances"]) != lim["instances"] for p in problems):
        raise ValueError(f"{path}: a problem without {lim['instances']} instances")
    return problems


def probe_tasks(path: str, sha256: str) -> list[Task]:
    return [task(p) for p in probe_problems(path, sha256)]


# ---------------------------------------------------------------------------------------------------------------
# Parameter ranges of the training families (around the census's settings, wider, on the shapes the families' notes
# keep in their bands; checked by `python -m evotaste.open_tasks.engine ranges`)


def _bin_packing(rng: random.Random) -> dict:
    shape = rng.randrange(4)
    if shape == 0:
        return {"capacity": 1000, "bins": rng.randint(30, 60), "pieces": [2, 4], "lo": rng.randint(100, 150),
                "hi": rng.randint(650, 700), "slack": rng.randint(10, 20)}
    if shape == 1:
        return {"capacity": 1000, "bins": rng.randint(40, 80), "pieces": [3, 5], "lo": 100, "hi": 500,
                "slack": rng.randint(10, 15)}
    if shape == 2:
        return {"capacity": 1000, "bins": rng.randint(40, 60), "pieces": [3, 4], "lo": 150, "hi": 450,
                "slack": rng.randint(8, 12)}
    return {"capacity": 10000, "bins": rng.randint(30, 50), "pieces": [4, 6], "lo": 800, "hi": 3500,
            "slack": rng.randint(80, 120)}


def _makespan(rng: random.Random) -> dict:  # not 10000 cut in 3 to 5 (500..5000): LPT sits at 0.75 to 0.83
    shape = rng.randrange(4)
    if shape == 0:
        return {"machines": rng.randint(5, 50), "length": 1000, "pieces": [2, 4], "lo": 100,
                "hi": rng.randint(600, 800)}
    if shape == 1:
        return {"machines": rng.randint(5, 40), "length": 1000, "pieces": [3, 5], "lo": 100, "hi": 500}
    if shape == 2:
        return {"machines": rng.randint(10, 30), "length": 1000, "pieces": [3, 6], "lo": 50, "hi": 500}
    return {"machines": rng.randint(15, 40), "length": 10000, "pieces": [2, 4], "lo": 1000, "hi": 7000}


def _p_median(rng: random.Random) -> dict:
    shape = rng.randrange(3)
    if shape == 0:
        n = rng.randint(100, 400)
        return {"n": n, "p": rng.randint(5, min(50, n // 6)), "uniform": 1, "clusters": 1, "spread": 0}
    if shape == 1:
        return {"n": rng.randint(200, 400), "p": rng.randint(5, 40), "uniform": 0, "clusters": rng.randint(8, 20),
                "spread": rng.randint(400, 800)}
    return {"n": rng.randint(300, 400), "p": rng.randint(10, 25), "uniform": 0.5, "clusters": rng.randint(8, 12),
            "spread": rng.randint(400, 600)}


def _set_cover(rng: random.Random) -> dict:
    shape = rng.randrange(3)
    if shape == 0:
        return {"n": rng.randint(100, 150), "sets": rng.randint(500, 750), "density": 0.05, "cost": 100}
    if shape == 1:
        return {"n": rng.randint(200, 500), "sets": rng.randint(1000, 2000), "density": 0.02,
                "cost": rng.choice([20, 100, 1000])}
    return {"n": rng.randint(250, 350), "sets": rng.randint(1250, 1750), "density": rng.choice([0.03, 0.04]),
            "cost": 100}


def _steiner_tree(rng: random.Random) -> dict:
    shape = rng.randrange(3)
    if shape == 0:
        n = rng.randint(150, 500)
        return {"graph": "random", "n": n, "edges": round(n * rng.uniform(2, 2.5)),
                "terminals": rng.randint(20, min(125, n // 4)), "weight": rng.choice([10, 100])}
    if shape == 1:
        return {"graph": "grid", "side": rng.randint(12, 20), "terminals": rng.randint(15, 40), "weight": 100}
    return {"graph": "geometric", "n": rng.randint(200, 400), "neighbours": rng.choice([4, 5, 6]),
            "terminals": rng.randint(20, 40)}


DRAWS = {"bin-packing": _bin_packing, "makespan": _makespan, "p-median": _p_median, "set-cover": _set_cover,
         "steiner-tree": _steiner_tree}


def draw_setting(name: str, rng: random.Random) -> dict:
    """A parameter setting of a training family from its ranges, redrawn while it is one of the census's settings
    (the probe and evaluation problems)."""
    if roles().get(name) != "training":
        raise ValueError(f"{name} is not a training family; the stream draws from {training_families()} only")
    fam = family(name)
    while True:
        params = DRAWS[name](rng)
        if params not in fam.settings.values():
            return params


# ---------------------------------------------------------------------------------------------------------------
# Problems and the training stream


def build_problem(job: tuple) -> dict:
    """One problem: hidden instances from their seeds, each with the seed its program is called with and the anchors
    [t, r] of its score, and the question; with BLAS on one thread, so that reference values do not depend on the
    machine. job = (problem id, family, params, seed parts, limits)."""
    from threadpoolctl import threadpool_limits

    from evotaste.open_tasks.census import question
    from evotaste.open_tasks.core import gap, trivial_value

    uid, name, params, parts, lim = job
    fam = family(name)
    instances, anchors = [], []
    with threadpool_limits(1):
        for i in range(lim["instances"]):
            inst = fam.generate(params, stable_seed("open-tasks-train-instance", *parts, i))
            run_seed = stable_seed("open-tasks-train-run", *parts, i)
            t, r = trivial_value(fam, inst, run_seed), fam.reference(inst, run_seed)
            if not gap(fam, t, r) > 0:
                raise RuntimeError(f"{uid} instance {i}: the trivial value {t} is not worse than the reference {r}")
            instances.append({"instance": inst, "seed": run_seed})
            anchors.append([t, r])
    return {"id": uid, "family": name, "setting": None, "params": params,
            "question": question(fam, params, lim["instances"], lim["time_limit_s"], lim["memory_mb"]),
            "instances": instances, "anchors": anchors, **run_limits(lim)}


def stream_jobs(seed: int, step: int, per_step: int, lim: dict) -> list[tuple]:
    """The build jobs of one step's problems: family by rotation, setting and instances from seeds of (run seed, step,
    position) alone."""
    fams = training_families()
    jobs = []
    for j in range(per_step):
        name = fams[(step * per_step + j) % len(fams)]
        params = draw_setting(name, random.Random(stable_seed("open-tasks-train-setting", seed, step, j)))
        jobs.append((f"{name}/train-{step}-{j}", name, params, (seed, step, j), lim))
    return jobs


def step_path(run_dir: Path, step: int) -> Path:
    return run_dir / STREAM_DIR / f"step_{step:06d}.jsonl.gz"


def build_stream(run_dir: Path, seed: int, steps: range, per_step: int, lim: dict, workers: int = SANDBOXES) -> None:
    """Compute the problems of the given steps that the run directory lacks (each step's file written atomically when
    complete), `workers` processes at a time."""
    todo = [s for s in steps if not step_path(run_dir, s).exists()]
    if not todo:
        return
    log.info("building the open-task stream: %d steps of %d problems", len(todo), per_step)
    spawn = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=spawn) as pool:
        futures = {s: [pool.submit(build_problem, job) for job in stream_jobs(seed, s, per_step, lim)] for s in todo}
        for s in todo:  # all steps' problems queued at once, so that no process waits for a step's slowest one
            write_jsonl_gz(step_path(run_dir, s), [f.result() for f in futures[s]])
            log.info("open-task stream step %d written", s)


class Stream:
    """The training stream of an open-task run, read from the steps `build_stream` wrote (the last step read is
    kept: every member of a worker takes the same one)."""

    def __init__(self, run_dir: Path, seed: int, per_step: int, lim: dict):
        self.run_dir, self.seed, self.per_step, self.lim = run_dir, seed, per_step, lim
        self._last: tuple[int, list[Task]] | None = None

    def train_batch(self, step: int, n: int) -> list[Task]:
        if n != self.per_step:
            raise ValueError(f"an open-task step has {self.per_step} problems, not {n}")
        if self._last is None or self._last[0] != step:
            path = step_path(self.run_dir, step)
            if not path.exists():
                raise RuntimeError(f"{path} is missing: `worker prepare` builds the open-task stream for the steps of "
                                   "the members' courses")
            problems = read_jsonl_gz(path)
            expected = [job[:3] for job in stream_jobs(self.seed, step, self.per_step, self.lim)]
            if [(p["id"], p["family"], p["params"]) for p in problems] != expected:
                raise RuntimeError(f"{path} is not the stream this code draws for step {step}")
            self._last = (step, [task(p) for p in problems])
        return list(self._last[1])


# ---------------------------------------------------------------------------------------------------------------
# Self-test of the parameter ranges


def ranges_selftest(per_family: int, workers: int, families: list[str] | None = None) -> int:
    """Draws `per_family` settings of every training family with development seeds (never a run's), builds their
    problems with the census's limits, runs the four reference programs on them as attempts are scored, and applies
    the census self-test's checks (bands and order) to each. Prints a table; returns the number of failing problems."""
    from evotaste.open_tasks.core import KINDS, program_text
    from evotaste.open_tasks.harness import Runner
    from evotaste.open_tasks.selftest import check

    lim = {"instances": 4, "time_limit_s": 2, "memory_mb": 1024}  # the census's (configs/open-tasks.yaml)
    jobs = []
    for name in families or training_families():
        for k in range(per_family):
            params = draw_setting(name, random.Random(stable_seed("open-tasks-ranges-dev", name, k)))
            jobs.append((f"{name}/dev-{k}", name, params, ("dev", name, k), lim))
    spawn = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=spawn) as pool:
        problems = list(pool.map(build_problem, jobs))
    runner = Runner(workers, lim["time_limit_s"], lim["memory_mb"])
    try:
        assessed = runner.evaluate([(family(p["family"]), p, program_text(family(p["family"]), kind))
                                    for p in problems for kind in KINDS])
    finally:
        runner.close()
    failures = 0
    print(f"{'problem':26s} {'trivial':>7s} {'standard':>8s} {'strong':>6s} {'invalid':>7s}  params")
    for n, p in enumerate(problems):
        scores = dict(zip(KINDS, assessed[n * len(KINDS):(n + 1) * len(KINDS)]))
        bad = check(scores)
        failures += bool(bad)
        s = {k: scores[k]["score"] for k in KINDS}
        print(f"{p['id']:26s} {s['trivial']:7.3f} {s['standard']:8.3f} {s['strong']:6.3f} {s['invalid']:7.3f}  "
              f"{p['params']}" + (f"  FAIL: {'; '.join(bad)}" if bad else ""))
    print(f"\n{len(problems)} problems, {failures} failing")
    return failures


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ranges", help="self-test of the training families' parameter ranges")
    r.add_argument("--per-family", type=int, default=12)
    r.add_argument("--workers", type=int, default=SANDBOXES)
    r.add_argument("--families", help="comma-separated training families (default: all)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    families = args.families.split(",") if args.families else None
    sys.exit(1 if ranges_selftest(args.per_family, args.workers, families) else 0)


if __name__ == "__main__":
    main()
