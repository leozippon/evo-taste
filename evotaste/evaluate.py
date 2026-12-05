"""Evaluation of adapters, or of the base model, on a run's fixed problems.

  python -m evotaste.evaluate run runs/<name> --adapters base,m00@300,population@300 --samples 8 [--shard i/n]
      [--tag T] [--chunk 32] [server overrides]

Adapters: `base` (the adapter-free model), a member (its last checkpoint), `<member>@<step>` (the adapter kept at a
probe step) or `population@<step>` (every member at that step). Every adapter attempts every fixed problem `samples`
times; an attempt's seed is a function of the adapter's content and the problem, the same in every shard and under any
label of the same adapter.

An evaluation is a stage (evotaste.stages) in runs/<name>/eval/<tag>/: its jobs are the (adapter, problem) pairs,
generated and scored chunk by chunk, so a killed evaluation loses the chunks in flight and the same command resumes
it, and `--shard i/n` on several cards takes the chunks i mod n. The manifest holds the run's fixed set and scoring
version, the adapters by content hash and the sample count: a tag is one such grid, and anything else under the same
tag is refused. The process that finds every chunk present writes summary.json: per label, the adapter's hash and
`member.summarize` of its records (mean score and share of valid programs, overall, by role and by family).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from evotaste import stages
from evotaste.cli import logged, revision, server_options, server_overrides, setup_logging
from evotaste.member import Run, attempt_records, load_state, summarize
from evotaste.open_tasks import problems
from evotaste.open_tasks.harness import SCORING
from evotaste.records import now, read_json, write_json
from evotaste.sampler import Request, serving
from evotaste.seeds import stable_seed
from evotaste.trainer import adapter_sha256
from evotaste.worker import run_server

log = logging.getLogger("evotaste.evaluate")
CHUNK = 32  # (adapter, problem) pairs per chunk: the unit of resumption and sharding


def resolve_adapter(run: Run, label: str) -> Path | None:
    """The adapter directory of a label; None for the base model."""
    if label == "base":
        return None
    member_id, _, step = label.partition("@")
    run.cfg.member(member_id)  # an unknown member fails here
    state = load_state(run.dir, member_id)
    if state is None or state.status == "new":
        raise SystemExit(f"{label}: the member has no checkpoint")
    path = run.dir / "members" / member_id / "checkpoints" / f"step_{int(step) if step else state.step:06d}"
    if not (path / "adapter_model.safetensors").exists():
        raise SystemExit(f"{label}: no adapter at {path} (adapters are kept at probe steps)")
    return path


def expand_adapters(run: Run, specs: list[str]) -> list[str]:
    """`population@S` stands for `<member>@S` of every member of the run; other labels pass through, order kept, no
    duplicates."""
    out = []
    for spec in specs:
        name, _, at = spec.partition("@")
        for label in [f"{m.id}@{int(at)}" for m in run.cfg.members] if name == "population" and at else [spec]:
            if label not in out:
                out.append(label)
    return out


def tag_dir(run_dir: Path, tag: str) -> Path:
    return Path(run_dir) / "eval" / tag


def evaluate(run_dir: Path, specs: list[str], samples: int, shard: str, tag: str | None, chunk: int,
             overrides: dict) -> None:
    run = Run(run_dir)
    if samples < 1 or chunk < 1:
        raise SystemExit("--samples and --chunk must be at least 1")
    labels = expand_adapters(run, specs)
    paths = {label: resolve_adapter(run, label) for label in labels}
    hashes = {label: None if path is None else adapter_sha256(path) for label, path in paths.items()}
    out = tag_dir(run.dir, tag or f"x{samples}")
    settings = {"run": run.cfg.name, "fixed_sha256": stages.sha256_file(problems.fixed_path(run.dir)),
                "scoring": SCORING, "adapters": hashes, "samples": samples, "max_tokens": run.cfg.probes.max_tokens}
    jobs = [(label, p) for label in labels for p in run.fixed]
    stages.open_stage(out, settings, len(jobs), chunk)
    todo = stages.todo(out, shard)
    log.info("%s: %d problems x %d adapters x %d samples in %d-job chunks, shard %s: %d chunks to do, revision %s", out,
             len(run.fixed), len(labels), samples, chunk, shard, len(todo), revision(run.cfg.name))
    if todo:
        with serving(run_server(run, overrides, f"eval-{out.name}"), run.cfg.name) as sampler:
            needed = dict.fromkeys(jobs[i][0] for c in todo for i in stages.jobs_of(out, c))
            names = {label: run.cfg.profile.path if paths[label] is None else sampler.load_existing(label, paths[label])
                     for label in needed}

            def generate(c: int):
                return sampler.generate([
                    Request(names[label], run.prompt(p["question"]), samples, run.cfg.probes.max_tokens,
                            stable_seed("eval", hashes[label] or "base", p["id"]))
                    for label, p in (jobs[i] for i in stages.jobs_of(out, c))])

            def score(c: int, results) -> list[dict]:
                rows = [(*jobs[i], k, s) for i, group in zip(stages.jobs_of(out, c), results)
                        for k, s in enumerate(group)]
                scored = attempt_records([(p, s) for _, p, _, s in rows])
                return [{"adapter": label, "adapter_sha256": hashes[label], "sample": k, **r}
                        for (label, _, k, _), r in zip(rows, scored)]

            stages.run_chunks(out, todo, generate, score)
    if not stages.todo(out) and not (out / "summary.json").exists():
        records = stages.read_stage(out, settings)
        write_json(out / "summary.json", {"time": now(), **settings, "adapters": {
            label: {"adapter_sha256": hashes[label], **summarize([r for r in records if r["adapter"] == label])}
            for label in labels}})
        log.info("summary written to %s", out / "summary.json")


def read(run_dir: Path, tag: str) -> tuple[dict, list[dict]]:
    """(summary, records) of a complete evaluation made under the current scoring version."""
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
    e.add_argument("run_dir", type=Path)
    e.add_argument("--adapters", required=True, help="comma-separated: base, <member>, <member>@<step>, and "
                                                     "population@<step> for every member at that step")
    e.add_argument("--samples", type=int, default=1, help="attempts per adapter and problem")
    e.add_argument("--shard", default="0/1", help="i/n: this process makes the chunks whose index is i mod n")
    e.add_argument("--tag", help="output subdirectory of runs/<name>/eval/ (default x<samples>)")
    e.add_argument("--chunk", type=int, default=CHUNK, help="(adapter, problem) pairs per chunk; fixed for a tag")
    server_options(e)
    args = ap.parse_args(argv)
    setup_logging(args.run_dir.name, f"eval-{args.tag or f'x{args.samples}'}")
    logged(evaluate, args.run_dir, [x for x in args.adapters.split(",") if x], args.samples, args.shard, args.tag,
           args.chunk, server_overrides(args))


if __name__ == "__main__":
    main()
