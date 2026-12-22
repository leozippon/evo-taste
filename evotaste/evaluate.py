"""Evaluation of adapters, or of the base model, on a run's fixed problems, by episodes (evotaste.episode).

  python -m evotaste.evaluate run <name> --adapters base,m00@150,population@150 --episodes 8 [--shard i/n]
      [--tag T] [--chunk 8] [server overrides]

Adapters: `base` (the adapter-free model), `<member>@<step>` (the adapter kept at a step training.keep names), a member
alone (its last kept adapter) or `population@<step>` (every member's last kept adapter at or before that step, so that
a member that failed earlier takes part with what it has). Every adapter plays `episodes` episodes of every problem,
under the run's episode settings; turn t of episode e of a problem is drawn with seed stable_seed("eval", the adapter's
hash or "base", the problem's id, e, t), the same in every shard and under any label of the same adapter. The census of
the base model is `--adapters base --episodes 8`, and `evotaste.refine` reports on it. A census run (config.Census) is
evaluated the same way, with the base model alone: that is how the usability gate (evotaste.gate) plays its families.

An evaluation is a stage (evotaste.stages) in runs/<name>/eval/<tag>/: its jobs are the (adapter, problem) pairs,
played chunk by chunk through all their turns, so a killed evaluation loses the chunks in flight and the same command
resumes it, and `--shard i/n` on several cards takes the chunks i mod n. Its records are the episodes' turn records
(episode.play) with the adapter. The manifest holds the problems' hash and the scoring version, the adapters by content
hash, the number of episodes and the run's episode settings with the system sentence and the texts: a tag is one such
grid, and anything else under the same tag is refused. The process that finds every chunk present writes summary.json:
per label, the adapter's hash and `episode.summary` of its records.

The blind families' problems are evaluated by `evotaste.harvest blind` alone, through `evaluate` below.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import logging
from pathlib import Path

from evotaste import episode, paths, stages
from evotaste.cli import logged, revision, server_options, server_overrides, setup_logging
from evotaste.member import Run, load_state
from evotaste.open_tasks import problems
from evotaste.open_tasks.harness import SCORING
from evotaste.records import now, read_json, write_json
from evotaste.sampler import serving
from evotaste.seeds import stable_seed
from evotaste.trainer import adapter_sha256
from evotaste.worker import run_server

log = logging.getLogger("evotaste.evaluate")
CHUNK = 8  # (adapter, problem) pairs per chunk, each with all its episodes: the unit of resumption and sharding
BLIND_TAG = "blind"  # the tag of a run's blind evaluation, which only evotaste.harvest makes


def kept_steps(run: Run, member_id: str) -> list[int]:
    """The steps at which the member's adapter is kept: those of its course's `keep` that it has committed."""
    state = load_state(run.dir, member_id)
    keep = run.cfg.training_of(run.cfg.member(member_id)).keep  # an unknown member fails here
    return [] if state is None else [s for s in keep if s <= state.step]


def resolve_adapter(run: Run, label: str) -> Path | None:
    """The adapter directory of a label; None for the base model."""
    if label == "base":
        return None
    member_id, _, step = label.partition("@")
    kept = kept_steps(run, member_id)
    if not kept or (step and int(step) not in kept):
        raise SystemExit(f"{label}: no kept adapter (those of {member_id}: steps {kept}; adapters are kept at the "
                         "steps training.keep names)")
    return run.dir / "members" / member_id / "adapters" / f"step_{int(step) if step else kept[-1]:06d}"


def expand_adapters(run: Run, specs: list[str]) -> list[str]:
    """`population@S` stands for `<member>@<its last kept step at or before S>` of every member of the run, of either
    role; other labels pass through, order kept, no duplicates."""
    out = []
    for spec in specs:
        name, _, at = spec.partition("@")
        labels = [spec]
        if name == "population" and at:
            last = {m.id: [s for s in kept_steps(run, m.id) if s <= int(at)] for m in run.cfg.members}
            missing = sorted(m for m, steps in last.items() if not steps)
            if missing:
                raise SystemExit(f"{spec}: no kept adapter of {', '.join(missing)} yet")
            labels = [f"{m}@{steps[-1]}" for m, steps in last.items()]
        out += [label for label in labels if label not in out]
    return out


def tag_dir(run_dir: Path, tag: str) -> Path:
    return Path(run_dir) / "eval" / tag


def evaluate(run: Run, out: Path, tasks: list[dict], tasks_sha256: str, labels: list[str], episodes: int, shard: str,
             chunk: int, overrides: dict, **more) -> None:
    """The evaluation stage `out`: every adapter of `labels` plays `episodes` episodes of every problem of `tasks`.
    `more` joins the stage's settings."""
    if episodes < 1 or chunk < 1 or not labels:
        raise SystemExit("episodes and chunk must be at least 1, and an adapter must be named")
    paths = {label: resolve_adapter(run, label) for label in labels}
    hashes = {label: None if path is None else adapter_sha256(path) for label, path in paths.items()}
    settings = {"run": run.cfg.name, "problems_sha256": tasks_sha256, "scoring": SCORING, "adapters": hashes,
                "episodes": episodes, "episode": dataclasses.asdict(run.cfg.episode), **more}
    jobs = [(label, p) for label in labels for p in tasks]
    stages.open_stage(out, settings, len(jobs), chunk)
    todo = stages.todo(out, shard)
    log.info("%s: %d problems x %d adapters x %d episodes in %d-job chunks, shard %s: %d chunks to do, revision %s",
             out, len(tasks), len(labels), episodes, chunk, shard, len(todo), revision(run.cfg.name))
    if todo:
        with serving(run_server(run, overrides, f"eval-{out.name}")) as sampler:
            needed = dict.fromkeys(jobs[i][0] for c in todo for i in stages.jobs_of(out, c))
            names = {label: run.cfg.model if paths[label] is None else sampler.load_existing(label, paths[label])
                     for label in needed}

            def make(c: int) -> list[dict]:  # the whole chunk, label by label, in run_chunks' generating threads
                made = []
                for label, group in itertools.groupby((jobs[i] for i in stages.jobs_of(out, c)), key=lambda j: j[0]):
                    played = episode.play(run.tokenizer, sampler, names[label],
                                          [(p, e) for _, p in group for e in range(episodes)], run.cfg.episode,
                                          lambda p, e, t: stable_seed("eval", hashes[label] or "base", p["id"], e, t))
                    made += [{"adapter": label, "adapter_sha256": hashes[label], **r}
                             for records, _ in played for r in records]
                return made

            stages.run_chunks(out, todo, make, lambda c, records: records)
    if not stages.todo(out) and not (out / "summary.json").exists():
        records = stages.read_stage(out, settings)
        write_json(out / "summary.json", {"time": now(), **settings, "adapters": {
            label: {"adapter_sha256": hashes[label], **episode.summary([r for r in records if r["adapter"] == label])}
            for label in labels}})
        log.info("summary written to %s", out / "summary.json")


def run_evaluation(run_dir: Path, specs: list[str], episodes: int, shard: str, tag: str | None, chunk: int,
                   overrides: dict) -> None:
    """`evaluate run`: the named adapters on the run's fixed problems."""
    if tag == BLIND_TAG:
        raise SystemExit(f"the tag {BLIND_TAG} is the blind evaluation's (python -m evotaste.harvest blind)")
    run = Run(run_dir)
    evaluate(run, tag_dir(run.dir, tag or f"x{episodes}"), list(run.fixed),
             stages.sha256_file(problems.fixed_path(run.dir)), expand_adapters(run, specs), episodes, shard, chunk,
             overrides)


def read(run_dir: Path, tag: str) -> tuple[dict, list[dict]]:
    """(summary, records) of a complete evaluation made under the current scoring version: every turn of every
    episode (episode.returned gives each episode's one program)."""
    out = tag_dir(run_dir, tag)
    if not (out / "summary.json").exists():
        raise SystemExit(f"{out}: not a complete evaluation (no summary.json)")
    summary = read_json(out / "summary.json")
    if summary["scoring"] != SCORING:
        raise SystemExit(f"{out} was scored under scoring version {summary['scoring']}, this code is at {SCORING}; "
                         "evaluate again")
    return summary, stages.read_stage(out, read_json(out / "manifest.json")["settings"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("run")
    e.add_argument("run_dir", type=paths.run, metavar="run")
    e.add_argument("--adapters", required=True, help="comma-separated: base, <member>, <member>@<step>, and "
                                                     "population@<step> for every member's last kept adapter by then")
    e.add_argument("--episodes", type=int, required=True, help="episodes per adapter and problem")
    e.add_argument("--shard", default="0/1", help="i/n: this process makes the chunks whose index is i mod n")
    e.add_argument("--tag", help="output subdirectory of runs/<name>/eval/ (default x<episodes>)")
    e.add_argument("--chunk", type=int, default=CHUNK, help="(adapter, problem) pairs per chunk; fixed for a tag")
    server_options(e)
    args = ap.parse_args(argv)
    setup_logging(args.run_dir.name, f"eval-{args.tag or f'x{args.episodes}'}")
    logged(run_evaluation, args.run_dir, [x for x in args.adapters.split(",") if x], args.episodes, args.shard,
           args.tag, args.chunk, server_overrides(args))


if __name__ == "__main__":
    main()
