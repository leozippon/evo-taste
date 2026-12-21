"""Worker CLI: prepare a run, build its training stream further, advance some of its members on one or two GPUs
(resumable), or record a prepared run's move to later code.

  python -m evotaste.worker prepare <name> [--stream-steps N]   # once per run, from configs/run/<name>.yaml
  python -m evotaste.worker stream <name> [--steps N]       # build the stream's missing steps (no GPU)
  python -m evotaste.worker run <name> --members m00,m01    # one process per GPU (pair); rerun to resume
  python -m evotaste.worker adopt <name> --reason "..."     # take over the current profile limits and scoring
  python -m evotaste.worker describe <name>                 # the run as JSON on standard output, for job tooling

A run is named: its directory is <name>/ under the runs root (evotaste.paths).

Run from the repository root with the GPUs pinned by CUDA_VISIBLE_DEVICES: `prepare` needs one (for the base model's
probe; the run's problems are built on CPU before it is used); `run` needs as many as the model profile's `cards`
(one shared by server and trainer, or two: the server on the first, the trainer on the second). `prepare` builds the
fixed problems and the whole training stream, or with --stream-steps its first N steps; `stream` builds the rest, or
up to step N, and may run while workers train. A worker that reaches a step that is not built stops with an error.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import fcntl
import json
import logging
import os
import time
from pathlib import Path

import torch
import yaml

from evotaste import config, paths
from evotaste.cli import logged, revision, server_options, server_overrides, setup_logging
from evotaste.member import (FAULTS, Member, Run, attempt_records, load_state, probe_requests, rollout_records,
                             summarize)
from evotaste.open_tasks import problems
from evotaste.open_tasks.harness import SCORING
from evotaste.records import atomic_write, now, read_json, write_json, write_jsonl_gz
from evotaste.sampler import Server, serving
from evotaste.trainer import Policy, gpu_processes

log = logging.getLogger("evotaste.worker")


def run_server(run: Run, overrides: dict, label: str, gpu: str | None = None) -> Server:
    """The run's vLLM server with the profile's flags and adapter support, on `gpu` alone (default: the visible GPU).
    Launch-time `overrides` replace the run's server settings for this process only: they change memory footprint and
    speed, never results."""
    settings = dataclasses.replace(run.cfg.server, **overrides)
    log.info("server settings (footprint and speed only, never results): %s%s", dataclasses.asdict(settings),
             f"; set at launch: {sorted(overrides)}" if overrides else "")
    return Server(paths.model(run.cfg.model), run.cfg.model, settings, run.cfg.lora.rank,
                  paths.logs() / run.cfg.name / f"vllm-{label}-{os.getpid()}.log",
                  extra_args=run.cfg.profile.server_args, gpu=gpu)


def placement(profile, model: str) -> tuple[str, str]:
    """(the server's GPU, the trainer's torch device) of a worker: one visible card for both, or two visible cards
    with the server on the first and the trainer on the second, as the profile's `cards` says."""
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
    if len(gpus) != profile.cards:
        layout = "one card for the server and the trainer" if profile.cards == 1 else "two cards, server and trainer"
        raise SystemExit(f"{model} needs {layout}: pin exactly {profile.cards} GPU(s) with CUDA_VISIBLE_DEVICES "
                         f"(now {os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    return gpus[0], "cuda" if profile.cards == 1 else "cuda:1"


# -- prepare -------------------------------------------------------------------------------------------------------

def freeze(name: str) -> Path:
    """Write the run's source config (configs/run/<name>.yaml), with its model's profile, into config.yaml of the run's
    directory, and prepared.json with the revision and the scoring version the run starts under. A run that exists
    must have been frozen from this very config."""
    config_path = config.RUN_CONFIGS / f"{name}.yaml"
    data = yaml.safe_load(config_path.read_text())
    if "profile" in data:
        raise SystemExit(f"{config_path}: a run config names its model; the profile comes from {config.MODELS_FILE}")
    cfg = config.load(config_path)  # validate before writing anything
    if cfg.name != name:
        raise SystemExit(f"{config_path} names the run {cfg.name!r}")
    data["profile"] = config.profile_entry(data["model"])
    run_dir = paths.run(name)
    if (run_dir / "config.yaml").exists():
        if yaml.safe_load((run_dir / "config.yaml").read_text()) != data:
            raise SystemExit(f"{run_dir} exists with a different config, or another profile of {data['model']} than "
                             f"{config.MODELS_FILE} holds now; a prepared run keeps both (use a new run name)")
        return run_dir
    atomic_write(run_dir / "config.yaml", yaml.safe_dump(data, sort_keys=False).encode())
    write_json(run_dir / "prepared.json", {"time": now(), "revision": revision(cfg.name), "scoring": SCORING})
    return run_dir


def build_stream(run: Run, steps: int | None, builders: int) -> None:
    """Build what the run's problems lack up to step `steps` of the training stream (default: all of it), `builders`
    processes at a time."""
    cfg = run.cfg
    if steps is not None and not 0 <= steps <= cfg.training.steps:
        raise SystemExit(f"the run has {cfg.training.steps} steps; {steps} asked for")
    if builders < 1:
        raise SystemExit("--builders must be at least 1")
    problems.prepare(run.dir, cfg.fixed_seed, cfg.seed, cfg.training.steps if steps is None else steps,
                     cfg.training.problems, builders)
    log.info("%s: the training stream is built to step %d of %d", run.dir, problems.built(run.dir),
             cfg.training.steps)


def prepare(name: str, overrides: dict, stream_steps: int | None = None, builders: int = problems.WORKERS) -> None:
    """Freeze the config, build the run's problems on CPU (the fixed set and the training stream, or its first
    `stream_steps` steps), record which fixed problems the probes use, and record the base model's answers to those:
    every member's reference. The base probe's summary is written last and marks the run as prepared; a prepare that
    was interrupted continues where it stopped."""
    run = Run(freeze(name))
    cfg = run.cfg
    build_stream(run, stream_steps, builders)
    problems.choose_probe(run.dir, cfg.fixed_seed, cfg.probes.settings)
    if not (run.dir / "base" / "probe_summary.json").exists():
        with serving(run_server(run, overrides, "prepare"), cfg.name) as sampler:
            samples = sampler.generate(probe_requests(cfg.model, run, "base"))
        records = [{"step": None, **r} for r in attempt_records([(p, g[0]) for p, g in zip(run.probed, samples)])]
        write_jsonl_gz(run.dir / "base" / "probe.jsonl.gz", records)
        summary = {"time": now(), **summarize(records)}
        write_json(run.dir / "base" / "probe_summary.json", summary)
        log.info("base probe: score %s, valid %s", summary["score_by_role"], summary["valid_by_role"])
    log.info("run %s prepared", run.dir)


# -- adopt ---------------------------------------------------------------------------------------------------------

# What a prepared run may take over from a later profile: nothing that decides a member's weights, its samples or what a
# record means, only the consistency limits and settings of memory and speed.
ADOPTABLE = ("check", "server", "token_budget", "allocator")


def adopt(run_dir: Path, reason: str) -> None:
    """Move a prepared run to the current code and model profile, as a deliberate, recorded step: the profile of its
    model in configs/models.yaml, which may differ from the frozen one only in ADOPTABLE keys, is written into the
    frozen config.yaml, and the run's scoring version becomes the code's (harness.SCORING: from then on its attempts
    are scored as this code scores them). What changed, with the old and new values, the time, the revision and the
    reason, is appended to prepared.json (`adopted`). Running workers keep what they started with until they are
    restarted."""
    data = yaml.safe_load((run_dir / "config.yaml").read_text())
    info = read_json(run_dir / "prepared.json")
    old, new = data["profile"], config.profile_entry(data["model"])
    changed = {k: {"old": old.get(k), "new": new.get(k)} for k in sorted(set(old) | set(new))
               if old.get(k) != new.get(k)}
    others = [k for k in changed if k not in ADOPTABLE]
    if others:
        raise SystemExit(f"{run_dir}: the profile of {data['model']} now differs in {others}, which a prepared run "
                         f"cannot take over (only {list(ADOPTABLE)})")
    if info["scoring"] != SCORING:
        changed["scoring"] = {"old": info["scoring"], "new": SCORING}
    if not changed:
        log.info("%s already has the current profile of %s and scoring version %d", run_dir, data["model"], SCORING)
        return
    config.parse({**data, "profile": new})  # the run must stay valid
    # The record is written first, so that no change goes unrecorded; a kill between the two files leaves a recorded
    # change that is not made yet, which the same command then only completes.
    last = (info.get("adopted") or [{"changed": {}}])[-1]["changed"]
    if any(last.get(k) != v for k, v in changed.items()):
        info.setdefault("adopted", []).append({"time": now(), "revision": revision(run_dir.name), "reason": reason,
                                               "changed": changed})
        write_json(run_dir / "prepared.json", {**info, "scoring": SCORING})
    atomic_write(run_dir / "config.yaml", yaml.safe_dump({**data, "profile": new}, sort_keys=False).encode())
    log.info("%s adopts: %s", run_dir, changed)


# -- describe ------------------------------------------------------------------------------------------------------

def describe(name: str) -> dict:
    """What a job needs to know about a run, from its frozen config once it is prepared and from its source config
    before: the model's name, the horizon (steps of a member's course) and every member with its step and whether it
    is done (its course completed), ended (failed) or still to run."""
    run_dir = paths.run(name)
    frozen = run_dir / "config.yaml"
    cfg = config.load(frozen if frozen.exists() else config.RUN_CONFIGS / f"{name}.yaml")
    status = {"done": "done", "failed": "ended"}
    members = []
    for m in cfg.members:
        s = load_state(run_dir, m.id)
        members.append({"id": m.id, "status": "to run" if s is None else status.get(s.status, "to run"),
                        "step": 0 if s is None else s.step})
    return {"run": cfg.name, "model": cfg.model, "steps": cfg.training.steps, "members": members}


# -- run -----------------------------------------------------------------------------------------------------------

def generate_for(run: Run, members: list[Member], requests_of) -> tuple[list, float]:
    """One concurrent generation for several members; returns per-member sample lists and the wall time."""
    t0 = time.perf_counter()
    requests, spans = [], []
    for m in members:
        reqs = requests_of(m)
        spans.append((len(requests), len(requests) + len(reqs)))
        requests += reqs
    samples = run.sampler.generate(requests)
    return [samples[a:b] for a, b in spans], time.perf_counter() - t0


def probe(run: Run, members: list[Member]) -> None:
    per_member, seconds = generate_for(run, members, Member.probe_requests)
    log.info("probe generation for %d member(s): %.0f s", len(members), seconds)
    for m, samples in zip(members, per_member):
        m.finish_probe(samples)


def update(m: Member, *step) -> bool:
    """`m.update` on its step; whether the step was made. A fault of the member's own (member.FAULTS) is not the
    worker's: the member tries the step once more or, at its second fault in a row, has failed, and the worker goes
    on with the others."""
    try:
        m.update(*step)
    except FAULTS as e:
        m.step_failed(e)
        return False
    return True


def step_overlapped(run: Run, members: list[Member], checkpoint_every: int,
                    sampler_thread: concurrent.futures.ThreadPoolExecutor) -> list[Member]:
    """Steps of a two-card worker, as a two-stage pipeline with one member in each stage: one member's generation and
    the scoring of its attempts (the sampler thread, the server's card) overlap another member's check, update and
    publication (this thread, the trainer's card), and members take turns. Each step is exactly the sequential
    worker's: it is prepared here (the problems, and requests against the member's latest published adapter, with its
    own seeds) only after the member's previous update is done, and `Member.update` then learns from it; only the
    member's own state enters, so the order in which members take their turns does not matter. A light checkpoint
    follows a step when due. A member whose step could not be made takes its turn again, unless it has failed. Once a
    member is due for a probe, no further step is started: the steps in flight are completed and the members due for
    a probe returned."""
    ready, due, stop = list(members), [], False

    def launch(m: Member):
        batch = m.step_problems()
        requests = m.rollout_requests(batch)

        def sample():
            t0 = time.perf_counter()
            samples = run.sampler.generate(requests)
            generate_s = time.perf_counter() - t0
            return m, batch, samples, rollout_records(batch, samples), generate_s
        return sampler_thread.submit(sample)

    future = None
    while True:
        if future is None:
            if stop or not ready:
                break
            future = launch(ready.pop(0))
        m, batch, samples, scored, generate_s = future.result()
        future = launch(ready.pop(0)) if ready and not stop else None
        t0 = time.perf_counter()
        if not update(m, batch, samples, scored, generate_s, 1):
            if not m.finished:
                ready.append(m)
            continue
        log.info("step: %s@%d (rollouts %.0f s, then %.0f s on the trainer%s)", m.id, m.state.step, generate_s,
                 time.perf_counter() - t0, " while the next member's were generated" if future else "")
        if m.probe_due():
            due.append(m)
            stop = True
            continue
        if m.checkpoint_due(checkpoint_every):
            m.light_checkpoint()
        ready.append(m)
    return due


def advance(run: Run, ids: list[str], checkpoint_every: int = 1, overlap: bool = False) -> None:
    """Advance the members to the end of their courses: a new member is probed as the base model it still is, then
    steps follow, all members' rollouts in one generation and their updates one after the other, or with `overlap`
    (two-card workers) through `step_overlapped`. Every probe writes a checkpoint; a light checkpoint (no probe) is
    written every `checkpoint_every` steps besides: every step by default, so that a death costs the step in flight.
    A member that fails (member.Member.fail) stops, and the others go on."""
    members = [Member(run, member_id) for member_id in ids]
    for m in members:
        m.restore()
    sampler_thread = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="sampler") if overlap else None
    try:
        while live := [m for m in members if not m.finished]:
            for m in live:
                if m.version is None:
                    m.publish()
            fresh = [m for m in live if m.state.status == "new"]
            if fresh:
                probe(run, fresh)
            stepping = [m for m in live if not m.finished]
            if stepping and sampler_thread is not None:
                due = step_overlapped(run, stepping, checkpoint_every, sampler_thread)
                if due:
                    probe(run, due)
            elif stepping:
                # in lockstep: members behind the others (a step tried again, an older checkpoint) catch up first
                stepping = [m for m in stepping if m.state.step == min(x.state.step for x in stepping)]
                batches = {m.id: m.step_problems() for m in stepping}
                per_member, seconds = generate_for(run, stepping, lambda m: m.rollout_requests(batches[m.id]))
                made = [m for m, samples in zip(stepping, per_member)
                        if update(m, batches[m.id], samples, rollout_records(batches[m.id], samples), seconds,
                                  len(stepping))]
                log.info("step: %s (rollouts %.0f s)", ", ".join(f"{m.id}@{m.state.step}" for m in made), seconds)
                due = [m for m in made if m.probe_due()]
                if due:
                    probe(run, due)
                for m in made:
                    if m not in due and m.checkpoint_due(checkpoint_every):
                        m.light_checkpoint()
            for m in live:
                if m.finished:
                    m.retire()
    finally:
        if sampler_thread is not None:
            sampler_thread.shutdown(wait=False, cancel_futures=True)


def lock_members(run: Run, ids: list[str]) -> list:
    """Exclusive per-member locks for the life of this process: two workers can never advance the same member."""
    handles = []
    for member_id in ids:
        run.cfg.member(member_id)  # unknown ids fail here
        path = run.dir / "locks" / f"{member_id}.lock"
        path.parent.mkdir(exist_ok=True)
        f = open(path, "w")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"member {member_id} is being advanced by another worker") from None
        handles.append(f)
    return handles


# CPU threads of a worker's torch: its CPU work is small (dtype conversion of an adapter, copies), and with torch's
# default of one thread per core several workers' OpenMP regions stall one another for tens of seconds.
WORKER_CPU_THREADS = 4


def run_worker(run_dir: Path, ids: list[str], checkpoint_every: int, overrides: dict, sequential: bool) -> None:
    torch.set_num_threads(WORKER_CPU_THREADS)
    run = Run(run_dir)
    if not (run.dir / "base" / "probe_summary.json").exists():
        raise SystemExit(f"{run.dir}: `worker prepare` has not finished (no base probe)")
    gpu, device = placement(run.cfg.profile, run.cfg.model)
    locks = lock_members(run, ids)
    log.info("worker pid %d, GPU %s (server on %s, trainer on %s), members %s, revision %s, scoring version %d; the "
             "training stream is built to step %d of %d", os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"), gpu,
             device, ids, revision(run.cfg.name), SCORING, problems.built(run.dir), run.cfg.training.steps)
    overlap = run.cfg.profile.cards == 2 and not sequential  # one card: server and trainer would contend
    log.info("steps %s", "overlap one member's generation with another's update" if overlap
             else "generate all members' rollouts, then update them in turn")

    def load_policy():  # while vLLM starts
        run.policy = Policy(run.cfg.profile, run.cfg.lora, run.cfg.trainer, device, path=paths.model(run.cfg.model))

    try:
        with serving(run_server(run, overrides, "worker-" + "-".join(ids), gpu), run.cfg.name, load_policy) as sampler:
            run.sampler = sampler
            try:
                advance(run, ids, checkpoint_every, overlap)
            except torch.OutOfMemoryError:  # before vLLM stops: co-tenants are the usual cause on this machine
                log.error("CUDA out of memory in pid %d; GPU memory now (find this pid's GPU):\n%s", os.getpid(),
                          gpu_processes())
                raise
        log.info("all members finished: %s", ", ".join(f"{m} {s.status}" for m in ids
                                                       if (s := load_state(run.dir, m)) is not None))
    finally:
        for f in locks:
            f.close()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="freeze the config, build the problems, record the base model's probe")
    p.add_argument("run", help="the run's name: its source config is configs/run/<name>.yaml")
    p.add_argument("--stream-steps", type=int, help="build only the first N steps of the training stream now "
                                                    "(default: all of them); `stream` builds the rest")
    server_options(p)
    s = sub.add_parser("stream", help="build the missing steps of a prepared run's training stream (no GPU)")
    s.add_argument("run_dir", type=paths.run, metavar="run")
    s.add_argument("--steps", type=int, help="build up to this step (default: all of the run's steps)")
    for builder in (p, s):
        builder.add_argument("--builders", type=int, default=problems.WORKERS,
                             help="processes that build problems at a time (speed only; default %(default)s)")
    a = sub.add_parser("adopt", help="move a prepared run to the current profile limits and scoring version, recorded "
                                     "in prepared.json")
    a.add_argument("run_dir", type=paths.run, metavar="run")
    a.add_argument("--reason", required=True, help="why, for the record")
    d = sub.add_parser("describe", help="print the run's model, horizon and members' progress as JSON")
    d.add_argument("run")
    r = sub.add_parser("run", help="advance members on the visible GPU(s); resumes from checkpoints")
    r.add_argument("run_dir", type=paths.run, metavar="run")
    r.add_argument("--members", required=True, help="comma-separated member ids of this worker")
    r.add_argument("--checkpoint-every", type=int, default=1, help="write a light checkpoint (no probe) every N steps "
                   "(default 1: a death costs the step in flight)")
    r.add_argument("--sequential", action="store_true", help="a two-card worker generates all members' rollouts, "
                   "then updates them in turn, instead of overlapping one member's generation with another's update")
    server_options(r)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        setup_logging(args.run, "prepare")
        logged(prepare, args.run, server_overrides(args), args.stream_steps, args.builders)
    elif args.cmd == "stream":
        setup_logging(args.run_dir.name, "stream")
        logged(lambda: build_stream(Run(args.run_dir), args.steps, args.builders))
    elif args.cmd == "describe":
        print(json.dumps(describe(args.run)), flush=True)
    elif args.cmd == "adopt":
        setup_logging(args.run_dir.name, "adopt")
        logged(adopt, args.run_dir, args.reason)
    else:
        ids = [s for s in args.members.split(",") if s]
        setup_logging(args.run_dir.name, "worker-" + "-".join(ids))
        if args.checkpoint_every < 1:
            raise SystemExit("--checkpoint-every must be at least 1")
        logged(run_worker, args.run_dir, ids, args.checkpoint_every, server_overrides(args), args.sequential)


if __name__ == "__main__":
    main()
