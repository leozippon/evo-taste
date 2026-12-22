"""The problems of a run: its fixed set (probes and evaluation) and its generated training stream.

A problem is a dict: `id`, `family`, `setting` (the name of one of the family's fixed settings, None for a drawn one),
`params`, `question` (the statement and the answer instruction, what the model is asked), `instances` (INSTANCES
hidden instances, each with the `seed` its program is called with), `anchors` ([t, r] per instance: the trivial
program's value and the reference value of the score), `practice` (PRACTICE practice instances of the same setting
with their anchors, what an episode's feedback reports on) and the limits of a run of a program (`time_limit_s`,
`memory_mb`). Everything in it is a pure function of seeds and of the family's code.

  fixed set   every fixed setting (FAMILY.settings) of every registered training and selection family, with
              instances from the run's `fixed_seed`: the same problems for every run with that seed. Evaluation
              uses all of it; probes all of it or, if the run says so, a seeded choice of settings per family
              (`choose_probe`), recorded in the run when it is prepared. A census run's fixed set is that of the
              families it names, all their fixed settings or the same seeded choice; a family without a role is
              reached there by name, and a blind family is refused when the set is built and whenever it is read
  stream      problem j of step t is of training family F[(t * per_step + j) mod |F|] (families in equal shares, F
              sorted, per_step the run's problems per step), with a setting drawn from the family's ranges (its
              module's `draw`), redrawn while it is one of the fixed settings, and fresh instances, all from seeds of
              (the run's seed, t, j) alone: every member sees the same problems at a step

Anchors cost CPU (the reference is often the family's strong program with several times its search), so a run's
problems are built once, into runs/<name>/problems/, where workers and evaluations only read: the fixed set and a
first block of stream steps by `worker prepare`, the further steps by `worker stream`, which may run while the run
trains (a step's file appears whole or not at all, and a worker that reaches a step without one stops). Host-side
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

from evotaste import open_tasks
from evotaste.open_tasks import families, family, module
from evotaste.open_tasks.core import gap, statement, trivial_value
from evotaste.open_tasks.harness import INSTRUCTION
from evotaste.records import read_json, read_jsonl_gz, write_json, write_jsonl_gz
from evotaste.sandbox import WORKERS
from evotaste.sandbox.host import OPENBLAS_CORETYPE
from evotaste.seeds import stable_seed

log = logging.getLogger(__name__)
DIR = "problems"  # under the run directory
# What every problem states and is scored under: the families' settings, score resolutions and reference programs
# were chosen for these.
INSTANCES = 4  # hidden instances per problem; the first is also run a second time (determinism)
PRACTICE = 2  # practice instances per problem: what an episode's feedback is about (evotaste.episode)
TIME_LIMIT_S = 2  # CPU seconds per run of a program on an instance, Python's start included
MEMORY_MB = 1024


def question(fam, params: dict) -> str:
    """What the model is asked: the statement and the answer instruction."""
    return (f"{statement(fam, params, INSTANCES, TIME_LIMIT_S, MEMORY_MB)}\n\n{INSTRUCTION} It must define the "
            f"function `{fam.function}`.")


def _instances(uid: str, fam, params: dict, n: int, tag: str, parts: tuple) -> tuple[list[dict], list[list[float]]]:
    """n instances of a setting with their anchors: instance i is generated from stable_seed(tag + "-instance", *parts,
    i) and its program called with stable_seed(tag + "-run", *parts, i)."""
    instances, anchors = [], []
    for i in range(n):
        inst = fam.generate(params, stable_seed(f"{tag}-instance", *parts, i))
        run_seed = stable_seed(f"{tag}-run", *parts, i)
        t, r = trivial_value(fam, inst, run_seed), fam.reference(inst, run_seed)
        if not gap(fam, t, r) > 0:
            raise RuntimeError(f"{uid} {tag} instance {i}: the trivial value {t} is not worse than the reference {r}")
        instances.append({"instance": inst, "seed": run_seed})
        anchors.append([t, r])
    return instances, anchors


def build_problem(job: tuple) -> dict:
    """One problem. job = (id, family, setting name or None, params, seed tag, seed parts): its INSTANCES hidden
    instances from seeds of (tag, *parts), and its PRACTICE practice instances, built alike from seeds of ("practice",
    id) alone, so that they are none of the hidden ones and every episode of the problem sees the same ones."""
    from threadpoolctl import threadpool_limits

    uid, name, setting, params, tag, parts = job
    fam = family(name)  # refuses a blind family
    with threadpool_limits(1):
        instances, anchors = _instances(uid, fam, params, INSTANCES, tag, parts)
        seen, known = _instances(uid, fam, params, PRACTICE, "practice", (uid,))
    return {"id": uid, "family": name, "setting": setting, "params": params, "question": question(fam, params),
            "instances": instances, "anchors": anchors, "practice": {"instances": seen, "anchors": known},
            "time_limit_s": TIME_LIMIT_S, "memory_mb": MEMORY_MB}


def build(jobs: list[tuple], seal=None, processes: int = WORKERS):
    """The problems of the jobs, in order, each as soon as it and those before it are ready; `processes` at a time,
    all jobs queued at once (no process waits for a slow problem). `seal`: what the caller unsealed its own process
    with (open_tasks.unseal), handed on to the building processes."""
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization:
        raise RuntimeError("building problems needs PYTHONHASHSEED=0 set before Python starts (source scripts/env.sh): "
                           "reference programs must run as programs do in the sandbox")
    if os.environ.get("OPENBLAS_CORETYPE") != OPENBLAS_CORETYPE:  # read once, when NumPy loads OpenBLAS
        raise RuntimeError(f"building problems needs OPENBLAS_CORETYPE={OPENBLAS_CORETYPE} set before Python starts "
                           "(source scripts/env.sh): reference values must not depend on the processor's BLAS kernel")
    with builders(seal, processes) as pool:
        yield from pool.map(build_problem, jobs)


def builders(seal=None, processes: int = WORKERS) -> concurrent.futures.ProcessPoolExecutor:
    """Fresh processes for building problems, with their parent's roles file and, given a seal, unsealed like it."""
    return concurrent.futures.ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"),
                                                  initializer=open_tasks.inherit,
                                                  initargs=(open_tasks.ROLES_FILE, seal))


def choose(fixed_seed: int, name: str, ids: list[str], n: int) -> list[str]:
    """A seeded choice of n of a family's fixed problems (by id), the same for a run's probes and a census."""
    if n > len(ids):
        raise ValueError(f"{n} fixed settings of {name} asked for; it has {len(ids)}")
    return random.Random(stable_seed("open-tasks-probe", fixed_seed, name)).sample(sorted(ids), n)


def fixed_jobs(seed: int, names: list[str] | None = None, settings: int | None = None) -> list[tuple]:
    """The build jobs of the fixed set: every fixed setting of the families `names` (default: every registered
    training and selection family), or `settings` of each (`choose`)."""
    jobs = []
    for name in families() if names is None else names:
        ids = {f"{name}/{setting}": (setting, params) for setting, params in family(name).settings.items()}
        chosen = set(ids if settings is None else choose(seed, name, list(ids), settings))
        jobs += [(uid, name, setting, params, "open-tasks", (seed, name, setting))
                 for uid, (setting, params) in ids.items() if uid in chosen]
    return jobs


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


def probe_path(run_dir: Path) -> Path:
    return Path(run_dir) / DIR / "probe.json"


def step_path(run_dir: Path, step: int) -> Path:
    return Path(run_dir) / DIR / "stream" / f"step_{step:06d}.jsonl.gz"


def prepare_fixed(run_dir: Path, fixed_seed: int, names: list[str] | None = None, settings: int | None = None,
                  processes: int = WORKERS) -> None:
    """Build the run's fixed set (`fixed_jobs`) unless it has one, which is the run's and is kept."""
    if not fixed_path(run_dir).exists():
        jobs = fixed_jobs(fixed_seed, names, settings)
        log.info("building the fixed set: %d problems of %d families", len(jobs), len({j[1] for j in jobs}))
        write_jsonl_gz(fixed_path(run_dir), list(build(jobs, processes=processes)))


def prepare(run_dir: Path, fixed_seed: int, stream_seed: int, steps: int, per_step: int,
            processes: int = WORKERS) -> None:
    """Build what a training run's directory lacks: the fixed set, and the problems of each of the first `steps` steps
    (a file per step, written atomically when complete). Existing files are the run's problems and are kept."""
    prepare_fixed(run_dir, fixed_seed, processes=processes)
    todo = [t for t in range(steps) if not step_path(run_dir, t).exists()]
    if not todo:
        return
    log.info("building the training stream: %d steps of %d problems", len(todo), per_step)
    problems = build([job for t in todo for job in stream_jobs(stream_seed, t, per_step)], processes=processes)
    for t in todo:  # a build that is interrupted keeps its finished steps
        write_jsonl_gz(step_path(run_dir, t), list(itertools.islice(problems, per_step)))
        log.info("training stream step %d written", t)


def fixed(run_dir: Path) -> tuple[dict, ...]:
    """The run's fixed set, in order. Refused if it holds problems of a family that has become blind since it was
    built (a census run prepared before the draw)."""
    out = _fixed(run_dir)
    blind = sorted({p["family"] for p in out if open_tasks.roles().get(p["family"]) == "blind"})
    if blind:
        raise open_tasks.Blind(f"{fixed_path(run_dir)} holds problems of the blind families {', '.join(blind)}: "
                               "nothing may be run on them")
    return out


@functools.lru_cache(maxsize=1)
def _fixed(run_dir: Path) -> tuple[dict, ...]:
    path = fixed_path(run_dir)
    if not path.exists():
        raise RuntimeError(f"{path} is missing: `worker prepare` builds a run's problems")
    return tuple(read_jsonl_gz(path))


def choose_probe(run_dir: Path, fixed_seed: int, settings: int | None) -> None:
    """Record which of the run's fixed problems its probes use: all of them, or `settings` of each family, drawn
    from the fixed seed. Written once, when the run is prepared; a choice that exists is the run's and is kept."""
    if probe_path(run_dir).exists():
        return
    by_family: dict[str, list[str]] = {}
    for p in fixed(run_dir):
        by_family.setdefault(p["family"], []).append(p["id"])
    chosen = set()
    for name, ids in by_family.items():
        chosen |= set(ids if settings is None else choose(fixed_seed, name, ids, settings))
    write_json(probe_path(run_dir), {"settings": settings,
                                     "problems": [p["id"] for p in fixed(run_dir) if p["id"] in chosen]})


@functools.lru_cache(maxsize=1)
def probe(run_dir: Path) -> tuple[dict, ...]:
    """The fixed problems the run's probes use, in the fixed set's order (`choose_probe`)."""
    path = probe_path(run_dir)
    if not path.exists():
        raise RuntimeError(f"{path} is missing: `worker prepare` records which fixed problems the probes use")
    ids = read_json(path)["problems"]
    chosen = tuple(p for p in fixed(run_dir) if p["id"] in set(ids))
    if [p["id"] for p in chosen] != ids:
        raise RuntimeError(f"{path} names problems that are not the run's fixed problems, in their order")
    return chosen


@functools.lru_cache(maxsize=2)  # the members of a worker take the same step one after another
def stream(run_dir: Path, step: int) -> tuple[dict, ...]:
    """The problems of a step of the run's training stream."""
    path = step_path(run_dir, step)
    if not path.exists():
        raise RuntimeError(f"{path} is missing: the training stream is built to step {built(run_dir)} only; build "
                           "it further with `python -m evotaste.worker stream`")
    return tuple(read_jsonl_gz(path))


def built(run_dir: Path) -> int:
    """How far the run's training stream is built: the number of its first steps that have their file."""
    return next(t for t in itertools.count() if not step_path(run_dir, t).exists())
