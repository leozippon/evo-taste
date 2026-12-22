"""Worker CLI: prepare a run, build its training stream further, advance one of its members (resumable), list a
member's files, describe a run, or record a prepared run's move to later code.

  python -m evotaste.worker prepare <name> [--stream-steps N]   # once per run, from configs/run/<name>.yaml
  python -m evotaste.worker stream <name> [--steps N]       # build the stream's missing steps (no GPU)
  python -m evotaste.worker run <name> --member <id>        # one process per member, on one card; rerun to resume
  python -m evotaste.worker files <name> --member <id>      # the member's committed files by class, as JSON
  python -m evotaste.worker check <name> --member <id>      # the consistency check on an untrained step, as JSON
  python -m evotaste.worker describe <name>                 # the run as JSON on standard output, for job tooling
  python -m evotaste.worker adopt <name> --reason "..."     # take over the current profile limits and scoring

A run is named: its directory is <name>/ under the runs root (evotaste.paths).

Run from the repository root with the GPU pinned by CUDA_VISIBLE_DEVICES: `prepare` needs one (for the base model's
probe; the run's problems are built on CPU before it is used), and so does `run`. A census run (config.Census) has
no members, stream or probe: `prepare` builds its fixed problems on CPU alone, and `evaluate run --adapters base` plays
them. `prepare` builds the fixed problems
and the whole training stream, or with --stream-steps its first N steps; `stream` builds the rest, or up to step N,
and may run while members train. A member that reaches a step that is not built stops with an error. After each
committed step `run` prints one line, `member <id> committed step <T> of <N>`, on standard output. `check` plays the
member's first step untrained, on one card, and prints the consistency check's measures on every row of it, so that a
model profile's limits are set from a measurement before its first update; it writes nothing of the member.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import os
import time
from pathlib import Path

import torch
import yaml

from evotaste import config, episode, paths
from evotaste.cli import logged, revision, server_options, server_overrides, setup_logging
from evotaste.member import (FAULTS, Member, Run, check_rows, check_stats, load_state, member_files, probe)
from evotaste.open_tasks import problems
from evotaste.open_tasks.harness import SCORING
from evotaste.records import atomic_write, now, read_json, write_json, write_jsonl_gz
from evotaste.sampler import Server, serving
from evotaste.trainer import Policy, Sequence, gpu_processes

log = logging.getLogger("evotaste.worker")


def run_server(run: Run, overrides: dict, label: str) -> Server:
    """The run's vLLM server with the profile's flags and adapter support, on the visible GPU.
    Launch-time `overrides` replace the run's server settings for this process only: they change memory footprint and
    speed, never results."""
    settings = dataclasses.replace(run.cfg.server, **overrides)
    log.info("server settings (footprint and speed only, never results): %s%s", dataclasses.asdict(settings),
             f"; set at launch: {sorted(overrides)}" if overrides else "")
    rank = None if run.cfg.census is not None else run.cfg.lora.rank  # a census serves no adapter
    return Server(paths.model(run.cfg.model), run.cfg.model, settings, rank,
                  paths.logs() / run.cfg.name / f"vllm-{label}-{os.getpid()}.log",
                  max_model_len=run.cfg.episode.context, extra_args=run.cfg.profile.server_args)


# -- prepare -------------------------------------------------------------------------------------------------------

def freeze(name: str) -> Path:
    """Write the run's source config (configs/run/<name>.yaml), with its model's profile and the episode's words
    (episode.TEXTS, under `episode.texts`), into config.yaml of the run's directory, and prepared.json with the revision
    and the scoring version the run starts under. A run that exists must have been frozen from this very config."""
    config_path = config.RUN_CONFIGS / f"{name}.yaml"
    data = yaml.safe_load(config_path.read_text())
    if "profile" in data:
        raise SystemExit(f"{config_path}: a run config names its model; the profile comes from {config.MODELS_FILE}")
    cfg = config.load(config_path)  # validate before writing anything
    if cfg.name != name:
        raise SystemExit(f"{config_path} names the run {cfg.name!r}")
    if cfg.episode.texts is not None:
        raise SystemExit(f"{config_path}: the episode's words are the code's (episode.TEXTS), not a run config's")
    data["profile"] = config.profile_entry(data["model"])
    data["episode"] = {**data["episode"], "texts": dict(episode.TEXTS)}
    run_dir = paths.run(name)
    if (run_dir / "config.yaml").exists():
        if yaml.safe_load((run_dir / "config.yaml").read_text()) != data:
            raise SystemExit(f"{run_dir} exists with a different config, another profile of {data['model']} than "
                             f"{config.MODELS_FILE} holds now, or other words of the episode than this code's; a "
                             "prepared run keeps all three (use a new run name)")
        return run_dir
    atomic_write(run_dir / "config.yaml", yaml.safe_dump(data, sort_keys=False).encode())
    write_json(run_dir / "prepared.json", {"time": now(), "revision": revision(cfg.name), "scoring": SCORING})
    return run_dir


def build_stream(run: Run, steps: int | None, builders: int) -> None:
    """Build what the run's problems lack up to step `steps` of the training stream (default: all of it), `builders`
    processes at a time."""
    cfg = run.cfg
    if cfg.census is not None:
        raise SystemExit(f"{run.dir} is a census run: it has no training stream")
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
    `stream_steps` steps), record which fixed problems the probes use, and record the base model's episodes on those
    (member.probe): every member's reference. The base probe's summary is written last and marks the run as prepared;
    a prepare that was interrupted continues where it stopped. A census run's is its fixed problems alone (no GPU)."""
    run = Run(freeze(name))
    cfg = run.cfg
    if cfg.census is not None:
        problems.prepare_fixed(run.dir, cfg.fixed_seed, cfg.census.families and list(cfg.census.families),
                               cfg.census.settings, builders)
        log.info("census run %s prepared: %d fixed problems", run.dir, len(run.fixed))
        return
    build_stream(run, stream_steps, builders)
    problems.choose_probe(run.dir, cfg.fixed_seed, cfg.probes.settings)
    if not (run.dir / "base" / "probe_summary.json").exists():
        with serving(run_server(run, overrides, "prepare")) as sampler:
            run.sampler = sampler
            records = [{"step": None, **r} for r in probe(run, cfg.model, "base")]
        write_jsonl_gz(run.dir / "base" / "probe.jsonl.gz", records)
        summary = {"time": now(), **episode.summary(records)}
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
    before: the model's name, the horizon (steps of a member's course, 0 for a census run) and every member with its
    step and whether it is done (its course completed), ended (failed) or still to run."""
    run_dir = paths.run(name)
    frozen = run_dir / "config.yaml"
    cfg = config.load(frozen if frozen.exists() else config.RUN_CONFIGS / f"{name}.yaml")
    status = {"done": "done", "failed": "ended"}
    members = []
    for m in cfg.members:
        s = load_state(run_dir, m.id)
        members.append({"id": m.id, "status": "to run" if s is None else status.get(s.status, "to run"),
                        "step": 0 if s is None else s.step})
    return {"run": cfg.name, "model": cfg.model, "steps": 0 if cfg.training is None else cfg.training.steps,
            "members": members}


# -- run -----------------------------------------------------------------------------------------------------------

def advance(run: Run, m: Member, overrides: dict) -> None:
    """Advance the member from its committed step to the end of its course, a step at a time on the one card it owns:
    a server phase, then a trainer phase. The server and the trainer are never open together. A member that fails
    (member.Member.fail) stops."""
    while not m.finished:
        played = server_phase(run, m, overrides)
        if played is not None:
            trainer_phase(run, m, *played)


def server_phase(run: Run, m: Member, overrides: dict) -> tuple | None:
    """Start vLLM on the card, serve the committed weights, record the probe if one is due (at step 0 the member's, as
    the base model it still is), play the step's episodes unless the member is finished, and stop the server. The
    episodes stay in memory for the trainer phase, with the seconds each part took (None when there are none)."""
    t0, played = time.perf_counter(), None
    with serving(run_server(run, overrides, m.id)) as sampler:
        run.sampler = sampler
        try:
            m.serve()
            timing = {"server_start_s": time.perf_counter() - t0, "probe_s": 0.0}
            if m.probe_due():
                t1 = time.perf_counter()
                m.finish_probe(m.play_probe())
                timing["probe_s"] = time.perf_counter() - t1
                log.info("%s probe at step %d: %.0f s", m.id, m.state.step, timing["probe_s"])
            if not m.finished:
                batch, played, timing["play_s"] = m.play_step()
            t2 = time.perf_counter()
        finally:
            run.sampler = None
    timing["server_stop_s"] = time.perf_counter() - t2
    return None if played is None else (batch, played, timing)


def trainer_phase(run: Run, m: Member, batch: list[dict], played: list, timing: dict) -> None:
    """Load the base model in this process, check and update on the step's episodes and commit (member.Member.update,
    with the seconds of the server phase's parts and of the load), then unload. A fault of the step's own is recorded
    (member.Member.step_failed) and the step is played again."""
    t0 = time.perf_counter()
    load_policy(run)
    m.load_weights()
    try:
        m.update(batch, played, {**timing, "load_s": time.perf_counter() - t0})
        log.info("%s step %d committed (episodes %.0f s, trainer %.0f s)", m.id, m.state.step, timing["play_s"],
                 time.perf_counter() - t0)
    except FAULTS as e:
        m.step_failed(e)
    unload(run, m)


def unload(run: Run, m: Member) -> None:
    """End a trainer phase: the policy and the member's weights go, and the process must hold no GPU memory any more
    (cuBLAS's workspaces included, which emptying the cache leaves), so that the next server phase has the card."""
    m.weights = run.policy = None
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        torch._C._cuda_clearCublasWorkspaces()
        left = torch.cuda.memory_allocated()
        if left:
            raise SystemExit(f"{m.id}: {left} bytes of GPU memory are still allocated after the trainer phase; the "
                             "server phase needs the card")


# CPU threads of a worker's torch: its CPU work is small (dtype conversion of an adapter, copies), and with torch's
# default of one thread per core several workers' OpenMP regions stall one another for tens of seconds.
WORKER_CPU_THREADS = 4


def one_card() -> str:
    """The one GPU CUDA_VISIBLE_DEVICES pins: a member's process runs on one card."""
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
    if len(gpus) != 1:
        raise SystemExit(f"a member runs on one card: pin exactly one GPU with CUDA_VISIBLE_DEVICES (now "
                         f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
    return gpus[0]


def prepared(run_dir: Path, member_id: str) -> Run:
    """The run of a member's process, once `prepare` has finished; an unknown member fails here."""
    torch.set_num_threads(WORKER_CPU_THREADS)
    run = Run(run_dir)
    if not (run.dir / "base" / "probe_summary.json").exists():
        raise SystemExit(f"{run.dir}: `worker prepare` has not finished (no base probe)")
    run.cfg.member(member_id)
    return run


def load_policy(run: Run) -> None:
    """The trainer's base model on the card, for a trainer phase."""
    if run.sampler is not None:
        raise RuntimeError("the trainer cannot load while a server phase is open")
    run.policy = Policy(run.cfg.profile, run.cfg.lora, run.cfg.trainer, path=paths.model(run.cfg.model))


def run_member(run_dir: Path, member_id: str, overrides: dict) -> None:
    """Advance one member to the end of its course on the one visible card, from its last committed step. Exits
    normally when the member is done or has failed by the run's rules, and with an error for anything else."""
    run = prepared(run_dir, member_id)
    state = load_state(run.dir, member_id)
    if state is not None and state.status in ("done", "failed"):
        log.info("%s has %s at step %d: nothing to do", member_id, state.status, state.step)
        return
    gpu = one_card()
    m = Member(run, member_id)
    m.take()
    log.info("member %s, pid %d, GPU %s, token %s, revision %s, scoring version %d; the training stream is built to "
             "step %d of %d", member_id, os.getpid(), gpu, m.token, revision(run.cfg.name), SCORING,
             problems.built(run.dir), run.cfg.training.steps)
    m.restore()
    try:
        advance(run, m, overrides)
    except torch.OutOfMemoryError:  # on a card the member owns, a defect: who holds the card, and stop
        log.error("CUDA out of memory in pid %d; GPU memory now:\n%s", os.getpid(), gpu_processes())
        raise
    log.info("%s %s at step %d", member_id, m.state.status, m.state.step)


def measure_check(run_dir: Path, member_id: str, overrides: dict) -> dict:
    """The consistency check's measures on every row of the member's first step, played by the untrained member (as
    a new member is: B = 0, the base model) and not trained, on the one visible card in a server phase and a trainer
    phase as a step is: over all rows, by turn, on the rows the check takes (check_rows) beside the profile's limits,
    and per row. Nothing of the member is written."""
    run, gpu = prepared(run_dir, member_id), one_card()
    m = Member(run, member_id)
    log.info("measuring the consistency check on %s's first step, untrained, on GPU %s", member_id, gpu)
    with serving(run_server(run, overrides, f"check-{member_id}")) as sampler:
        run.sampler = sampler
        m.serve()
        batch, played, _ = m.play_step()
        run.sampler = None
    answered = [(r, a) for records, turns in played for r, a in zip(records[1:], turns)]
    load_policy(run)
    m.load_weights()
    rows = m.row_checks([Sequence(a.prompt, a.sample.token_ids) for _, a in answered],
                        [a.sample.token_logprobs for _, a in answered], list(range(len(answered))))
    unload(run, m)
    turns, n = run.cfg.episode.turns, run.cfg.training.episodes
    return {"run": run.cfg.name, "member": member_id, "step": 0, "limits": dataclasses.asdict(run.cfg.profile.check),
            "all": check_stats(rows), "check": check_stats([rows[i] for i in check_rows(len(batch), n, turns, 0)]),
            "by_turn": {t: check_stats(rows[t - 1::turns]) for t in range(1, turns + 1)},
            "rows": [{"position": i // (n * turns), "episode": r["episode"], "turn": r["turn"],
                      "prompt_tokens": r["prompt_tokens"], "completion_tokens": x["tokens"],
                      "token_mean_abs": round(x["token_abs"] / x["tokens"], 5),
                      "seq_abs_per_token": round(x["seq_abs"] / x["tokens"], 5)}
                     for i, ((r, _), x) in enumerate(zip(answered, rows))]}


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
    f = sub.add_parser("files", help="print a member's committed files by class as JSON")
    f.add_argument("run_dir", type=paths.run, metavar="run")
    f.add_argument("--member", required=True)
    r = sub.add_parser("run", help="advance one member on the visible GPU to the end of its course; resumes")
    c = sub.add_parser("check", help="print the consistency check's measures on a member's untrained first step")
    for parser in (r, c):
        parser.add_argument("run_dir", type=paths.run, metavar="run")
        parser.add_argument("--member", required=True)
        server_options(parser)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        setup_logging(args.run, "prepare")
        logged(prepare, args.run, server_overrides(args), args.stream_steps, args.builders)
    elif args.cmd == "stream":
        setup_logging(args.run_dir.name, "stream")
        logged(lambda: build_stream(Run(args.run_dir), args.steps, args.builders))
    elif args.cmd == "describe":
        print(json.dumps(describe(args.run)), flush=True)
    elif args.cmd == "files":
        config.load(args.run_dir / "config.yaml").member(args.member)  # an unknown member fails here
        print(json.dumps(member_files(args.run_dir, args.member)), flush=True)
    elif args.cmd == "adopt":
        setup_logging(args.run_dir.name, "adopt")
        logged(adopt, args.run_dir, args.reason)
    elif args.cmd == "check":
        setup_logging(args.run_dir.name, f"check-{args.member}")
        print(json.dumps(logged(measure_check, args.run_dir, args.member, server_overrides(args))), flush=True)
    else:
        setup_logging(args.run_dir.name, f"member-{args.member}")
        logged(run_member, args.run_dir, args.member, server_overrides(args))


if __name__ == "__main__":
    main()
