"""An open-task run at a glance, for deciding its clones (docs/dev/OPEN_TASKS_NOTES.md, "In the engine").

    python -m evotaste.analysis.open_run runs/<name> [--out DIR]

Per lineage and committed probe step, and for the base model's probe: the mean score, the mean score of valid
programs and the share of valid programs, by role; the mean answer length and the share cut off; the deviation from
the base model of the adapter the probe used (`check.deviation` of the update at that step, absent until that update is
done); and, from the phase instrument (evotaste/open_tasks/phases.py) applied to the probe's valid programs, the share
with an improvement phase and the share of those whose phase works, by role. Then the probe attempts of every lineage,
step and role by status (valid, cut off, no program, crash, late, invalid, not reproducible), and each lineage's
deviation per update.

The instrument's readings are made once per probe file and kept under DIR/phases/ (DIR defaults to
results/<name>/open-run), so a later call measures only new probes; the table is printed and written to
DIR/report.txt. Probes and history are read as committed: the probes in state.json, the last history record of each
step.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evotaste import config
from evotaste.open_tasks import engine, family
from evotaste.records import read_json, read_jsonl, read_jsonl_gz, write_jsonl_gz

ROLES = ("training", "selection")


def lineages(run_dir: Path) -> list[str]:
    return sorted(d.name for d in (run_dir / "members").iterdir() if (d / "state.json").exists())


def probe_files(run_dir: Path) -> list[tuple[str, int | None, Path, dict]]:
    """(lineage or "base", step, probe responses, probe summary) of every committed probe, the base model's first."""
    out = [("base", None, run_dir / "base" / "probe_responses.jsonl.gz", read_json(run_dir / "base" /
                                                                                   "probe_summary.json"))]
    for lin in lineages(run_dir):
        for summary in read_json(run_dir / "members" / lin / "state.json")["probes"]:
            s = summary["step"]
            out.append((lin, s, run_dir / "members" / lin / "probe_responses" / f"step_{s:06d}.jsonl.gz", summary))
    return out


def deviations(run_dir: Path, lin: str) -> dict[int, float]:
    """step -> deviation of the adapter at that step from the base model (the step's update's consistency check)."""
    out = {}
    for h in read_jsonl(run_dir / "members" / lin / "history.jsonl"):
        if h["phase"] == "amp" and "deviation" in h["check"]:
            out[h["step"]] = h["check"]["deviation"]  # a step redone after a restart: its last record
    return out


def phase_records(run_dir: Path, out: Path, workers: int) -> dict[tuple[str, int | None], list[dict]]:
    """The instrument's reading of every valid program of every committed probe, measured where not kept yet."""
    from evotaste.open_tasks.phases import Instrument

    cfg = config.load(run_dir / "config.yaml")
    problems = {p["id"]: p for p in engine.probe_problems(cfg.open_tasks.problems, cfg.open_tasks.sha256)}
    lim = engine.limits(engine.problems_manifest(cfg.open_tasks.problems))
    readings, instrument = {}, None
    try:
        for lin, step, responses, _ in probe_files(run_dir):
            path = out / "phases" / ("base.jsonl.gz" if step is None else f"{lin}/step_{step:06d}.jsonl.gz")
            if not path.exists():
                instrument = instrument or Instrument(workers, lim["time_limit_s"], lim["memory_mb"])
                valid = [r for r in read_jsonl_gz(responses) if r["correct_any"]]
                jobs = [(family(r["family"]), problems[r["uid"]], r["extracted"],
                         [x["value"] for x in r["assessment"]["instances"]]) for r in valid]
                write_jsonl_gz(path, [{"uid": r["uid"], "family": r["family"], "domain": r["domain"]} | reading
                                      for r, reading in zip(valid, instrument.measure(jobs))])
            readings[(lin, step)] = read_jsonl_gz(path)
    finally:
        if instrument is not None:
            instrument.close()
    return readings


def _share(k: int, n: int) -> str:
    return f"{k / n:4.0%} ({k}/{n})" if n else "   –"


STATUSES = (("ok", "valid"), ("cut off", "cut off"), ("no program", "no program"), ("crash", "crash"),
            ("late", "late"), ("invalid", "invalid"), ("nondeterministic", "not reproducible"))


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def table(run_dir: Path, readings: dict) -> str:
    head = (f"{'lineage':10s} {'step':>4s}  {'score: train  select':>20s}  {'of valid: train  select':>23s}  "
            f"{'valid: train  select':>20s}  {'tokens':>6s}  {'cut':>4s}  {'deviation':>9s}  {'phase: train':>16s} "
            f"{'select':>13s}  {'works: train':>16s} {'select':>13s}")
    lines, statuses = [head], [f"{'lineage':10s} {'step':>4s}  {'role':9s} {'n':>3s}  "
                                + "  ".join(f"{name:>8s}" if len(name) <= 8 else name for _, name in STATUSES)]
    devs = {lin: deviations(run_dir, lin) for lin in lineages(run_dir)}
    for lin, step, responses, s in probe_files(run_dir):
        records = read_jsonl_gz(responses)
        dev = None if step is None else devs[lin].get(step)
        phase, works, of_valid = [], [], []
        for role in ROLES:
            rs = [r for r in readings[(lin, step)] if r["domain"] == role]
            with_phase = [r for r in rs if r["phase"]]
            phase.append(_share(len(with_phase), len(rs)))
            works.append(_share(sum(r["effect"] == "working" for r in with_phase), len(with_phase)))
            mine = [r for r in records if r["domain"] == role]
            of_valid.append(_mean(r["reward"] for r in mine if r["correct_any"]))
            counts = [sum(r["assessment"]["status"] == status for r in mine) for status, _ in STATUSES]
            statuses.append(f"{lin:10s} {'-' if step is None else step:>4}  {role:9s} {len(mine):3d}  "
                            + "  ".join(f"{c:{max(8, len(name))}d}" for c, (_, name) in zip(counts, STATUSES)))
        score = [s["by_domain"].get(role, float("nan")) for role in ROLES]
        valid = [s["valid_by_domain"].get(role, float("nan")) for role in ROLES]
        lines.append(f"{lin:10s} {'-' if step is None else step:>4}  {score[0]:13.3f} {score[1]:7.3f}  "
                     f"{of_valid[0]:16.3f} {of_valid[1]:7.3f}  {valid[0]:13.2f} {valid[1]:7.2f}  "
                     f"{s['completion_tokens']:6.0f}  {s['truncated']:4.2f}  "
                     f"{'–' if dev is None else f'{dev:.4f}':>9s}  "
                     f"{phase[0]:>16s} {phase[1]:>13s}  {works[0]:>16s} {works[1]:>13s}")
    lines += ["", "Probe attempts by status:", *statuses]
    lines += ["", "Deviation from the base model after each update (step: deviation):"]
    for lin, d in devs.items():
        lines.append(f"{lin:10s} " + "  ".join(f"{t}: {v:.4f}" for t, v in sorted(d.items()) if t > 0))
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, help="output directory (default results/<name>/open-run)")
    ap.add_argument("--workers", type=int, default=engine.SANDBOXES, help="sandbox runs at a time for the instrument")
    args = ap.parse_args(argv)
    if config.load(args.run_dir / "config.yaml").open_tasks is None:
        raise SystemExit(f"{args.run_dir} is not an open-task run")
    out = args.out or Path("results") / args.run_dir.name / "open-run"
    text = table(args.run_dir, phase_records(args.run_dir, out, args.workers))
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
