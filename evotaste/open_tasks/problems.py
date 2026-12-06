"""The problems of a run: its fixed set (probes and evaluation) and its generated training stream.

A problem is a dict: `id`, `family`, `setting` (the name of one of the family's fixed settings, None for a drawn one),
`params`, `question` (the statement and the answer instruction, what the model is asked), `instances` (INSTANCES
hidden instances, each with the `seed` its program is called with), `anchors` ([t, r] per instance: the trivial
program's value and the reference value of the score) and the limits of a run of a program (`time_limit_s`,
`memory_mb`). Everything in it is a pure function of seeds and of the family's code.

  fixed set   every fixed setting (FAMILY.settings) of every registered training and selection family, with
              instances from the run's `fixed_seed`: the same problems for every run with that seed
  stream      problem j of step t is of training family F[(t * per_step + j) mod |F|] (families in equal shares, F
              sorted, per_step the run's problems per step), with a setting drawn from the family's ranges (its
              module's `draw`), redrawn while it is one of the fixed settings, and fresh instances, all from seeds of
              (the run's seed, t, j) alone: every member sees the same problems at a step

Anchors cost CPU (the reference is often the family's strong program with several times its search), so `prepare`
builds everything a run needs once, into runs/<name>/problems/, where workers and evaluations only read. Host-side
reference programs run as programs do in the sandbox: BLAS on one thread and the hash seed fixed at 0, so that no
value depends on the machine or the process.
"""

from __future__ import annotations

import concurrent.futures
import functools
import itertools
import logging
import multiprocessing
import os
import random
import sys
from pathlib import Path

from evotaste.open_tasks import families, family, module, unseal
from evotaste.open_tasks.core import gap, statement, trivial_value
from evotaste.open_tasks.harness import INSTRUCTION
from evotaste.records import read_jsonl_gz, write_jsonl_gz
from evotaste.sandbox import WORKERS
from evotaste.seeds import stable_seed

log = logging.getLogger(__name__)
DIR = "problems"  # under the run directory
# What every problem states and is scored under: the families' settings, score resolutions and reference programs
# were chosen for these.
INSTANCES = 4  # hidden instances per problem; the first is also run a second time (determinism)
TIME_LIMIT_S = 2  # CPU seconds per run of a program on an instance, Python's start included
MEMORY_MB = 1024


def question(fam, params: dict) -> str:
    """What the model is asked: the statement and the answer instruction."""
    return (f"{statement(fam, params, INSTANCES, TIME_LIMIT_S, MEMORY_MB)}\n\n{INSTRUCTION} It must define the "
            f"function `{fam.function}`.")


def build_problem(job: tuple) -> dict:
    """One problem. job = (id, family, setting name or None, params, seed tag, seed parts): instance i is generated
    from stable_seed(tag + "-instance", *parts, i) and its program called with stable_seed(tag + "-run", *parts, i)."""
    from threadpoolctl import threadpool_limits

    uid, name, setting, params, tag, parts = job
    fam = family(name)  # refuses a blind family
    instances, anchors = [], []
    with threadpool_limits(1):
        for i in range(INSTANCES):
            inst = fam.generate(params, stable_seed(f"{tag}-instance", *parts, i))
            run_seed = stable_seed(f"{tag}-run", *parts, i)
            t, r = trivial_value(fam, inst, run_seed), fam.reference(inst, run_seed)
            if not gap(fam, t, r) > 0:
                raise RuntimeError(f"{uid} instance {i}: the trivial value {t} is not worse than the reference {r}")
            instances.append({"instance": inst, "seed": run_seed})
            anchors.append([t, r])
    return {"id": uid, "family": name, "setting": setting, "params": params, "question": question(fam, params),
            "instances": instances, "anchors": anchors, "time_limit_s": TIME_LIMIT_S, "memory_mb": MEMORY_MB}


def build(jobs: list[tuple], seal=None):
    """The problems of the jobs, in order, each as soon as it and those before it are ready; WORKERS processes at a
    time, all jobs queued at once (no process waits for a slow problem). `seal`: what the caller unsealed its own
    process with (open_tasks.unseal), handed on to the building processes."""
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization:
        raise RuntimeError("building problems needs PYTHONHASHSEED=0 set before Python starts (source scripts/env.sh): "
                           "reference programs must run as programs do in the sandbox")
    with builders(seal) as pool:
        yield from pool.map(build_problem, jobs)


def builders(seal=None) -> concurrent.futures.ProcessPoolExecutor:
    """WORKERS fresh processes for building problems; with a seal, unsealed like their parent."""
    unsealed = {} if seal is None else {"initializer": unseal, "initargs": (seal,)}
    return concurrent.futures.ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn"), **unsealed)


def fixed_jobs(seed: int, names: list[str] | None = None) -> list[tuple]:
    """The build jobs of the fixed set: every fixed setting of the families `names` (default: every registered
    training and selection family)."""
    return [(f"{name}/{setting}", name, setting, params, "open-tasks", (seed, name, setting))
            for name in (families() if names is None else names) for setting, params in family(name).settings.items()]


def draw_setting(name: str, rng: random.Random) -> dict:
    """A setting of a family from its ranges (its module's `draw`), drawn again while it is one of the family's fixed
    settings: the one place that keeps drawn settings off the fixed ones. The stream draws for training families
    only (`stream_jobs`); the self-test also for the others that have ranges."""
    mod, fixed = module(name), family(name).settings.values()
    if not hasattr(mod, "draw"):
        raise ValueError(f"{name} has no ranges to draw a setting from")
    while True:
        params = mod.draw(rng)
        if params not in fixed:
            return params


def stream_jobs(seed: int, step: int, per_step: int) -> list[tuple]:
    """The build jobs of a step's problems."""
    fams = families("training")
    jobs = []
    for j in range(per_step):
        name = fams[(step * per_step + j) % len(fams)]
        params = draw_setting(name, random.Random(stable_seed("open-tasks-train-setting", seed, step, j)))
        jobs.append((f"{name}/train-{step}-{j}", name, None, params, "open-tasks-train", (seed, step, j)))
    return jobs


def fixed_path(run_dir: Path) -> Path:
    return Path(run_dir) / DIR / "fixed.jsonl.gz"


def step_path(run_dir: Path, step: int) -> Path:
    return Path(run_dir) / DIR / "stream" / f"step_{step:06d}.jsonl.gz"


def prepare(run_dir: Path, fixed_seed: int, stream_seed: int, steps: int, per_step: int) -> None:
    """Build what the run directory lacks: the fixed set, and the problems of each of `steps` steps (a file per step,
    written atomically when complete). Existing files are the run's problems and are kept."""
    if not fixed_path(run_dir).exists():
        jobs = fixed_jobs(fixed_seed)
        log.info("building the fixed set: %d problems of %d families", len(jobs), len({j[1] for j in jobs}))
        write_jsonl_gz(fixed_path(run_dir), list(build(jobs)))
    todo = [t for t in range(steps) if not step_path(run_dir, t).exists()]
    if not todo:
        return
    log.info("building the training stream: %d steps of %d problems", len(todo), per_step)
    problems = build([job for t in todo for job in stream_jobs(stream_seed, t, per_step)])
    for t in todo:  # a build that is interrupted keeps its finished steps
        write_jsonl_gz(step_path(run_dir, t), list(itertools.islice(problems, per_step)))
        log.info("training stream step %d written", t)


@functools.lru_cache(maxsize=1)
def fixed(run_dir: Path) -> tuple[dict, ...]:
    """The run's fixed set, in order."""
    path = fixed_path(run_dir)
    if not path.exists():
        raise RuntimeError(f"{path} is missing: `worker prepare` builds a run's problems")
    return tuple(read_jsonl_gz(path))


@functools.lru_cache(maxsize=2)  # the members of a worker take the same step one after another
def stream(run_dir: Path, step: int) -> tuple[dict, ...]:
    """The problems of a step of the run's training stream."""
    path = step_path(run_dir, step)
    if not path.exists():
        raise RuntimeError(f"{path} is missing: `worker prepare` builds the stream for the members' courses")
    return tuple(read_jsonl_gz(path))
