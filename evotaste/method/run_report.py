"""A run at a glance, from its probes and its history: the training pilot's four questions per member and probe step
(docs/design/refinement-run-proposal.md, "The training pilot"), then the mechanical reading of method.

    python -m evotaste.method.run_report <name> [--out DIR]

1. Cost. Per member and stretch of steps from one probe to the next: the mean minutes of each part of a step as its
   history line times it (the server's start with the adapter's load, the probe, the episodes, the server's stop, the
   trainer's load, the consistency check, the update) and their sum; the median time between consecutive commits,
   which also holds the checkpoint's write (and any restart); the mean rows (answered turns) and rows trained (those
   with a weight), and the update's peak memory. A history line written before a part was timed shows it as -.
2. Signal. Per member and probe, and for the base model's probe: the mean score on the training and on the selection
   families, and the change of the training score since the member's probe at step 0, paired by problem, with its
   standard error over problems. Per member, the training reward of every step (the mean reward of its episodes) as
   a least-squares trend per 10 steps with its standard error, and the standard deviation of the steps around it.
3. Reward holding up. Per member and probe: the share of episodes that return the given program, and the returned
   programs that show a sign of introspection; per turn, the share of answers by outcome (harness.OUTCOMES: cut off,
   no program, crash, late, invalid, nondeterministic, and ok, the running ones).
4. Change. Per member, the deviation from the base model of the adapter at each step (`check.deviation` of the
   update made from it). Per probe step, how far the members' probes lie apart: over every pair, the root mean square
   over the probe problems of the difference of their mean returned scores. At step 0 every member is the base model
   probed under its own seed, and the run's base probe joins them, so that line is how far probes of one model differ
   by their seeds alone.
5. The members that failed, with the step and the reason.
6. Revisions. Per member and probe, over every answer, the mean of each reading of refine.revisions over the answers
   it applies to (the gain of a running answer over the program that counted before it, the share of the last program
   it keeps, whether it builds on the program that counts rather than on the last one, its share of the time limit),
   and after each failed outcome (a crash, late, invalid or no program) the share of next answers that run.
7. Method. From the phase instrument (phases.py) on the probes' valid returned programs: the share with an
   improvement phase and the share of those whose phase works, by role; and at every probe step, for each mechanical
   feature that varies there, how much of its variation lies between lineages (the intraclass correlation of the
   members on values centred by problem, with its p against member labels shuffled within problems,
   stats.between_lineages), by role, over the members of the population and within each learning-rate stratum. The
   five readings of section 6 are features too, read on every answer they apply to and centred by problem and turn.

A probe's episodes are read by the program they return (episode.returned), one per episode, but for the outcomes by
turn, which read every answer. The instrument's readings are made once per probe and kept under DIR/readings-<version>/
(DIR defaults to results/<name>/run-report), so a later call measures only new probes; the report is printed and
written to DIR/report.txt. Probes and history are read as committed: the probes in state.json, the history lines of
committed steps.
"""

from __future__ import annotations

import argparse
import itertools
import math
import statistics
from datetime import datetime
from pathlib import Path

from evotaste import config, episode, paths, refine
from evotaste.method import phases
from evotaste.method.stats import between_lineages
from evotaste.open_tasks import family, problems
from evotaste.open_tasks.harness import OUTCOMES
from evotaste.records import read_json, read_jsonl, read_jsonl_gz, write_jsonl_gz

ROLES = ("training", "selection")
PARTS = (("server_start_s", "start"), ("probe_s", "probe"), ("play_s", "episodes"), ("server_stop_s", "stop"),
         ("load_s", "load"), ("check_s", "check"), ("update_s", "update"))  # a step's parts, as its history times them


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


def history(run_dir: Path, member: str) -> list[dict]:
    """The history lines of the member's committed steps: a live or stopped run's history may hold later lines."""
    committed = read_json(run_dir / "members" / member / "state.json")["step"]
    return [h for h in read_jsonl(run_dir / "members" / member / "history.jsonl") if h["step"] < committed]


def deviations(run_dir: Path, member: str) -> dict[int, float]:
    """step -> deviation of the adapter at that step from the base model (the consistency check of the update made
    from it), for the member's committed updates."""
    return {h["step"]: h["check"]["deviation"] for h in history(run_dir, member)}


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


def _num(x: float | None, spec: str) -> str:
    return "–" if x is None or math.isnan(x) else format(x, spec)


def _label(member: str, step: int | None) -> str:
    return f"{member:10s} {'-' if step is None else step:>4}"


def problem_means(records: list[dict], role: str | None = None) -> dict[str, float]:
    """Per problem (of `role`, or every one), the mean score of the episodes, from their returned programs."""
    by: dict[str, list[float]] = {}
    for r in episode.returned(records):
        if role is None or r["role"] == role:
            by.setdefault(r["problem"], []).append(r["reward"])
    return {p: _mean(x) for p, x in by.items()}


def cost(run_dir: Path) -> list[str]:
    head = f"{'member':10s} {'steps':>9s}  " + " ".join(f"{name:>8s}" for _, name in PARTS) + \
        f" {'sum':>8s} {'commits':>8s} {'rows':>6s} {'trained':>7s} {'peak GiB':>8s}"
    lines = ["1. Cost: per member and stretch of steps from one probe to the next, the mean minutes per step of each "
             "part, their sum and the median minutes between commits; the mean rows and rows trained per step; the "
             "update's peak memory", head]
    for member in member_ids(run_dir):
        lines_of = history(run_dir, member)
        marks = [p["step"] for p in read_json(run_dir / "members" / member / "state.json")["probes"]]
        times = {h["step"]: datetime.fromisoformat(h["time"]) for h in lines_of}
        for a, b in zip(marks, [*marks[1:], math.inf]):
            hs = [h for h in lines_of if a <= h["step"] < b]
            if not hs:
                continue
            parts = [_mean(h["timing"][k] / 60 for h in hs) if all(k in h["timing"] for h in hs) else float("nan")
                     for k, _ in PARTS]
            gaps = [(times[h["step"]] - times[h["step"] - 1]).total_seconds() / 60 for h in hs
                    if h["step"] - 1 in times]
            peak = [h["peak_alloc_gib"] for h in hs if "peak_alloc_gib" in h]
            rows = _mean(h["rows"] for h in hs) if all("rows" in h for h in hs) else float("nan")
            stretch = f"{hs[0]['step']}-{hs[-1]['step']}"
            lines.append(f"{member:10s} {stretch:>9s}  "
                         + " ".join(f"{_num(x, '.2f'):>8s}" for x in parts)
                         + f" {_num(sum(parts), '.2f'):>8s}"
                         + f" {_num(statistics.median(gaps) if gaps else None, '.2f'):>8s}"
                         + f" {_num(rows, '.0f'):>6s} {_num(_mean(h['sequences'] for h in hs), '.0f'):>7s}"
                         + f" {_num(max(peak) if peak else None, '.1f'):>8s}")
    return lines


def signal(run_dir: Path, probes: dict) -> list[str]:
    lines = ["2. Signal: the mean score on the training and the selection families at each probe, and the change of "
             "the training score since the member's probe at step 0, paired by problem (standard error over problems)",
             f"{'member':10s} {'step':>4s}  {'training':>8s} {'selection':>9s}  {'change':>7s} {'se':>6s} "
             f"{'problems':>8s}"]
    for (member, step), (records, summary) in probes.items():
        score = [summary["score_by_role"].get(role, float("nan")) for role in ROLES]
        change = se = n = None
        if step:
            before, now = (problem_means(probes[(member, s)][0], "training") for s in (0, step))
            d = [now[p] - before[p] for p in before if p in now]
            n, change = len(d), _mean(d)
            se = statistics.stdev(d) / math.sqrt(n) if n > 1 else None
        lines.append(f"{_label(member, step)}  {score[0]:8.3f} {score[1]:9.3f}  {_num(change, '+.3f'):>7s} "
                     f"{_num(se, '.3f'):>6s} {'' if n is None else n:>8}")
    lines += ["", "The training reward of every step: its least-squares trend per 10 steps (standard error) and the "
              "standard deviation of the steps around it",
              f"{'member':10s} {'steps':>5s}  {'first':>6s} {'last':>6s}  {'trend':>7s} {'se':>6s}  {'sd':>6s}"]
    for member in member_ids(run_dir):
        steps = history(run_dir, member)
        xs, ys = [h["step"] for h in steps], [h["reward"] for h in steps]
        slope = se = sd = None
        if len(xs) >= 3:
            mx, my = _mean(xs), _mean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            sd = math.sqrt(sum((y - my - slope * (x - mx)) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 2))
            se = sd / math.sqrt(sxx)
        lines.append(f"{member:10s} {len(xs):5d}  {_num(ys[0] if ys else None, '.3f'):>6s} "
                     f"{_num(ys[-1] if ys else None, '.3f'):>6s}  {_num(slope and 10 * slope, '+.3f'):>7s} "
                     f"{_num(se and 10 * se, '.3f'):>6s}  {_num(sd, '.3f'):>6s}")
    return lines


def holding(probes: dict, turns: int) -> list[str]:
    lines = ["3. Reward holding up: the share of episodes that return the given program, and the returned programs "
             "with a sign of introspection",
             f"{'member':10s} {'step':>4s}  {'given':>14s}  {'introspection':>13s}"]
    for (member, step), (records, _) in probes.items():
        returned = episode.returned(records)
        lines.append(f"{_label(member, step)}  {_share(sum(r['turn'] == 0 for r in returned), len(returned)):>14s}  "
                     f"{sum(bool(r['introspection']) for r in returned):13d}")
    lines += ["", "By turn, the share of answers by outcome (ok: a running program)",
              f"{'member':10s} {'step':>4s} {'turn':>4s}  " + " ".join(f"{o:>{max(6, len(o))}s}" for o in OUTCOMES)]
    for (member, step), (records, _) in probes.items():
        for t in range(1, turns + 1):
            answers = [r for r in records if r["turn"] == t]
            lines.append(f"{_label(member, step)} {t:4d}  " + " ".join(
                f"{_mean(r['status'] == o for r in answers):>{max(6, len(o))}.2f}" for o in OUTCOMES))
    return lines


def change(run_dir: Path, probes: dict) -> list[str]:
    lines = ["4. Change: the deviation from the base model of the adapter at each step (step: deviation)"]
    for member in member_ids(run_dir):
        lines.append(f"{member:10s} " + "  ".join(f"{t}: {v:.4f}"
                                                  for t, v in sorted(deviations(run_dir, member).items())))
    lines += ["", "How far the members' probes lie apart: over every pair, the root mean square over the probe "
              "problems of the difference of their mean scores (step 0: probes of the base model under different "
              "seeds, the run's base probe included)",
              f"{'step':>4s}  {'pairs':>5s}  {'mean':>6s}  {'max':>6s}"]
    for step in sorted({s for _, s in probes if s is not None}):
        means = {m: problem_means(records) for (m, s), (records, _) in probes.items()
                 if s == step or (step == 0 and s is None)}
        far = [math.sqrt(_mean((means[a][p] - means[b][p]) ** 2 for p in means[a] if p in means[b]))
               for a, b in itertools.combinations(sorted(means), 2)]
        if far:
            lines.append(f"{step:4d}  {len(far):5d}  {_mean(far):6.3f}  {max(far):6.3f}")
    return lines


def revised(probes: dict) -> list[str]:
    lines = ["6. Revisions: over every answer of the probe, the mean of each reading over the answers it applies to "
             "(refine.revisions), and after each failed outcome the share of next answers that run; their numbers in "
             "brackets",
             f"{'member':10s} {'step':>4s}  " + " ".join(f"{h:>14s}" for h in (
                 "gain", "kept", "on counting", "time", "after crash", "after late", "after invalid", "after none"))]
    for (member, step), (records, _) in probes.items():
        answers, cells = refine.revisions(records), []
        for k in ("gain", "kept", "on_counting", "time"):
            xs = [x[k] for x in answers if x[k] is not None]
            cells.append(f"{_num(_mean(xs), '+.3f' if k == 'gain' else '.3f')} ({len(xs)})")
        for f in refine.FAILURES:
            xs = [x["recovers"] for x in answers if x["before"] == f]
            cells.append(f"{_num(_mean(xs), '.2f')} ({len(xs)})")
        lines.append(f"{_label(member, step)}  " + " ".join(f"{c:>14s}" for c in cells))
    return lines


def method(found: dict) -> list[str]:
    lines = ["7. Method: of the probes' valid returned programs, the share with an improvement phase and the share of "
             "those whose phase works",
             f"{'member':10s} {'step':>4s}  {'phase: training':>16s} {'selection':>13s}  {'works: training':>16s} "
             f"{'selection':>13s}"]
    for (member, step), rs in found.items():
        phase, works = [], []
        for role in ROLES:
            mine = [r for r in rs if r["role"] == role]
            with_phase = [r for r in mine if r["phase"]]
            phase.append(_share(len(with_phase), len(mine)))
            works.append(_share(sum(r["effect"] == "working" for r in with_phase), len(with_phase)))
        lines.append(f"{_label(member, step)}  {phase[0]:>16s} {phase[1]:>13s}  {works[0]:>16s} {works[1]:>13s}")
    return lines


def probe_records(run_dir: Path) -> dict[tuple[str, int | None], tuple[list[dict], dict]]:
    """(member or "base", step) -> (records, summary) of every committed probe, the base model's first."""
    return {(member, step): (read_jsonl_gz(path), summary) for member, step, path, summary in probe_files(run_dir)}


def table(run_dir: Path, found: dict, probes: dict) -> str:
    """Sections 1 to 6 and the first part of 7, from the readings and the probes (probe_records)."""
    turns = config.load(run_dir / "config.yaml").episode.turns
    failed = [(member, state["failure"]) for member in member_ids(run_dir)
              if (state := read_json(run_dir / "members" / member / "state.json"))["status"] == "failed"]
    lines = [*cost(run_dir), "", *signal(run_dir, probes), "", *holding(probes, turns), "", *change(run_dir, probes),
             "", "5. Members that failed:" + ("" if failed else " none"),
             *(f"{member:10s} at step {f['step']}: {f['reason']}" for member, f in failed), "", *revised(probes), "",
             *method(found)]
    return "\n".join(lines) + "\n"


def trajectory(run_dir: Path, found: dict, revised: dict) -> str:
    """Per probe step, role, group of members and mechanical feature: the lineages' share of the variation. The
    features are those of the method readings `found` of a probe's valid returned programs, within problems, and the
    readings of every answer `revised` (refine.revisions, by member and step) that they apply to, within a problem's
    turn."""
    cfg = config.load(run_dir / "config.yaml")
    rate = {m.id: cfg.training_of(m).lr for m in cfg.members if m.role == "member"}
    groups = {"all members": set(rate)}
    if len(set(rate.values())) > 1:
        groups |= {f"lr {lr:g}": {m for m, x in rate.items() if x == lr} for lr in sorted(set(rate.values()))}
    lines = ["Variation between lineages at each probe step (icc: the lineages' share of a feature's variation within "
             "problems, or for a revision's reading within a problem's turn; p against member labels shuffled there):",
             f"{'step':>4s}  {'role':9s} {'members':13s} {'feature':24s} {'n':>5s} {'share':>6s} {'icc':>7s} {'p':>6s}"]
    for step in sorted({s for _, s in found if s is not None}):
        for role in ROLES:
            for name, ids in groups.items():
                values: dict[str, list] = {}  # feature -> (member, problem or problem's turn, value)
                for member in sorted(ids):
                    for r in found.get((member, step), []):
                        if r["role"] == role and (f := phases.features(r)) is not None:
                            for feature, v in f.items():
                                values.setdefault(feature, []).append((member, r["problem"], v))
                    for x in revised.get((member, step), []):
                        for k in refine.READINGS:
                            if x["role"] == role and x[k] is not None:
                                values.setdefault(f"revision: {k.replace('_', ' ')}", []).append(
                                    (member, f"{x['problem']} turn {x['turn']}", x[k]))
                for feature, rows in values.items():
                    share = between_lineages(*zip(*rows))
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
    found, probes = readings(args.run_dir, out), probe_records(args.run_dir)
    text = table(args.run_dir, found, probes) + "\n" + trajectory(
        args.run_dir, found, {k: refine.revisions(records) for k, (records, _) in probes.items()})
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
