"""A run at a glance, over its probe steps.

    python -m evotaste.method.run_report <name> [--out DIR]

Per member and committed probe step, and for the base model's probe: the mean score, the mean score of valid
programs and the share of valid programs, by role; the mean answer length and the share cut off; the deviation from
the base model of the adapter the probe used (`check.deviation` of the update at that step, absent until that update is
done); and, from the phase instrument (phases.py) applied to the probe's valid programs, the share with an improvement
phase and the share of those whose phase works, by role. Then the members that failed, with the step and the reason;
the probe episodes of every member, step and role by the status of the program they return, with the number whose
program shows a sign of introspection; and each member's deviation per update.

Then the trajectory: at every probe step, for each mechanical feature of method (has a phase, has a working phase,
each kind of improvement) that varies there, how much of its variation lies between lineages: the intraclass
correlation of the members on values centred by problem, with its p against member labels shuffled within problems
(stats.between_lineages, as in the comparison report), by role, over the members of the population (baselines apart)
and within each learning-rate stratum. A probe's programs are those its episodes return (episode.returned), one per
episode.

The instrument's readings are made once per probe and kept under DIR/readings-<version>/ (DIR defaults to
results/<name>/run-report), so a later call measures only new probes; the table is printed and written to
DIR/report.txt. Probes and history are read as committed: the probes in state.json, the last history record of each
step.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from evotaste import config, episode, paths
from evotaste.method import phases
from evotaste.method.stats import between_lineages
from evotaste.open_tasks import family, problems
from evotaste.open_tasks.harness import OUTCOMES
from evotaste.records import read_json, read_jsonl, read_jsonl_gz, write_jsonl_gz

ROLES = ("training", "selection")


def member_ids(run_dir: Path) -> list[str]:
    return sorted(d.name for d in (run_dir / "members").iterdir() if (d / "state.json").exists())


def probe_files(run_dir: Path) -> list[tuple[str, int | None, Path, dict]]:
    """(member or "base", step, probe records, probe summary) of every committed probe, the base model's first."""
    out = [("base", None, run_dir / "base" / "probe.jsonl.gz", read_json(run_dir / "base" / "probe_summary.json"))]
    for member in member_ids(run_dir):
        for summary in read_json(run_dir / "members" / member / "state.json")["probes"]:
            s = summary["step"]
            out.append((member, s, run_dir / "members" / member / "probes" / f"step_{s:06d}.jsonl.gz", summary))
    return out


def deviations(run_dir: Path, member: str) -> dict[int, float]:
    """step -> deviation of the adapter at that step from the base model (the consistency check of the update made
    from it), for the member's committed updates: a live or stopped run's history may hold later lines."""
    committed = read_json(run_dir / "members" / member / "state.json")["step"]
    return {h["step"]: h["check"]["deviation"] for h in read_jsonl(run_dir / "members" / member / "history.jsonl")
            if h["step"] < committed}


def readings(run_dir: Path, out: Path) -> dict[tuple[str, int | None], list[dict]]:
    """The instrument's reading of every valid returned program of every committed probe, measured where not kept
    yet."""
    by_id = {p["id"]: p for p in problems.fixed(run_dir)}
    found = {}
    for member, step, records, _ in probe_files(run_dir):
        path = out / f"readings-{phases.READING}" / ("base.jsonl.gz" if step is None else
                                                      f"{member}/step_{step:06d}.jsonl.gz")
        if not path.exists():
            valid = [r for r in episode.returned(read_jsonl_gz(records)) if r["valid"]]
            measured = phases.measure([(family(r["family"]), by_id[r["problem"]], r["program"],
                                        [x["value"] for x in r["instances"]]) for r in valid])
            write_jsonl_gz(path, [{"problem": r["problem"], "family": r["family"], "role": r["role"]} | reading
                                  for r, reading in zip(valid, measured)])
        found[(member, step)] = read_jsonl_gz(path)
    return found


def _share(k: int, n: int) -> str:
    return f"{k / n:4.0%} ({k}/{n})" if n else "   –"


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def table(run_dir: Path, found: dict) -> str:
    head = (f"{'member':10s} {'step':>4s}  {'score: train  select':>20s}  {'of valid: train  select':>23s}  "
            f"{'valid: train  select':>20s}  {'tokens':>6s}  {'cut':>4s}  {'deviation':>9s}  {'phase: train':>16s} "
            f"{'select':>13s}  {'works: train':>16s} {'select':>13s}")
    lines = [head]
    statuses = [f"{'member':10s} {'step':>4s}  {'role':9s} {'n':>3s}  " + "  ".join(
        f"{o:>{max(8, len(o))}s}" for o in OUTCOMES) + "  introspection"]
    devs = {member: deviations(run_dir, member) for member in member_ids(run_dir)}
    for member, step, path, s in probe_files(run_dir):
        records = episode.returned(read_jsonl_gz(path))
        dev = None if step is None else devs[member].get(step)
        phase, works, of_valid = [], [], []
        for role in ROLES:
            rs = [r for r in found[(member, step)] if r["role"] == role]
            with_phase = [r for r in rs if r["phase"]]
            phase.append(_share(len(with_phase), len(rs)))
            works.append(_share(sum(r["effect"] == "working" for r in with_phase), len(with_phase)))
            mine = [r for r in records if r["role"] == role]
            of_valid.append(_mean(r["reward"] for r in mine if r["valid"]))
            counts = [sum(r["status"] == o for r in mine) for o in OUTCOMES]
            statuses.append(f"{member:10s} {'-' if step is None else step:>4}  {role:9s} {len(mine):3d}  "
                            + "  ".join(f"{c:{max(8, len(o))}d}" for c, o in zip(counts, OUTCOMES))
                            + f"  {sum(bool(r['introspection']) for r in mine):13d}")
        score = [s["score_by_role"].get(role, float("nan")) for role in ROLES]
        valid = [s["valid_by_role"].get(role, float("nan")) for role in ROLES]
        lines.append(f"{member:10s} {'-' if step is None else step:>4}  {score[0]:13.3f} {score[1]:7.3f}  "
                     f"{of_valid[0]:16.3f} {of_valid[1]:7.3f}  {valid[0]:13.2f} {valid[1]:7.2f}  "
                     f"{s['completion_tokens']:6.0f}  {s['truncated']:4.2f}  "
                     f"{'–' if dev is None else f'{dev:.4f}':>9s}  "
                     f"{phase[0]:>16s} {phase[1]:>13s}  {works[0]:>16s} {works[1]:>13s}")
    failed = [(member, state["failure"]) for member in member_ids(run_dir)
              if (state := read_json(run_dir / "members" / member / "state.json"))["status"] == "failed"]
    lines += ["", "Members that failed:" + ("" if failed else " none")]
    lines += [f"{member:10s} at step {f['step']}: {f['reason']}" for member, f in failed]
    lines += ["", "Probe episodes by the status of the program they return:", *statuses]
    lines += ["", "Deviation from the base model after each update (step: deviation):"]
    for member, d in devs.items():
        lines.append(f"{member:10s} " + "  ".join(f"{t}: {v:.4f}" for t, v in sorted(d.items()) if t > 0))
    return "\n".join(lines) + "\n"


def trajectory(run_dir: Path, found: dict) -> str:
    """Per probe step, role, group of members and mechanical feature: the lineages' share of the variation."""
    cfg = config.load(run_dir / "config.yaml")
    rate = {m.id: cfg.training_of(m).lr for m in cfg.members if m.role == "member"}
    groups = {"all members": set(rate)}
    if len(set(rate.values())) > 1:
        groups |= {f"lr {lr:g}": {m for m, x in rate.items() if x == lr} for lr in sorted(set(rate.values()))}
    lines = ["Variation between lineages at each probe step (icc: the lineages' share of a feature's variation within "
             "problems; p against member labels shuffled within problems):",
             f"{'step':>4s}  {'role':9s} {'members':13s} {'feature':24s} {'n':>5s} {'share':>6s} {'icc':>7s} {'p':>6s}"]
    for step in sorted({s for _, s in found if s is not None}):
        for role in ROLES:
            for name, ids in groups.items():
                rows = [(member, r["problem"], f) for member in sorted(ids) for r in found.get((member, step), [])
                        if r["role"] == role and (f := phases.features(r)) is not None]
                for feature in (rows[0][2] if rows else ()):
                    share = between_lineages(*zip(*[(m, p, f[feature]) for m, p, f in rows]))
                    if share is not None:
                        lines.append(f"{step:4d}  {role:9s} {name:13s} {feature:24s} {share['attempts']:5d} "
                                     f"{share['share']:6.2f} {share['lineages_icc']:7.3f} "
                                     f"{share['icc_permutation_p']:6.3f}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=paths.run, metavar="run")
    ap.add_argument("--out", type=Path, help="output directory (default results/<name>/run-report)")
    args = ap.parse_args(argv)
    out = args.out or paths.results() / args.run_dir.name / "run-report"
    found = readings(args.run_dir, out)
    text = table(args.run_dir, found) + "\n" + trajectory(args.run_dir, found)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
