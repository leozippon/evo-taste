"""Reading method mechanically: the report (docs/dev/OPEN_TASKS_SPEC.md, WP-O2; the instrument is
evotaste/open_tasks/phases.py).

  python -m evotaste.analysis.open_task_phases configs/open-tasks.yaml [--families F,G] [--out DIR] [--boot 1000]

Reads the census's phases stage (every valid attempt of each model, read and measured, and the families' reference
programs) and writes report.txt and figures.json to DIR, by default <census>/analysis/phases. Per model, per family and
overall, with intervals from a bootstrap over problems within families (the census report's):

  - among valid attempts, the share with an improvement phase, and among those the share whose phase works (it
    improved the answer on some instance), changed the answer without improving it, is inert (changed nothing where
    there was something to gain), had nothing to gain, or could not be measured; the share of valid attempts left
    unknown
  - the score of construction-only attempts, of attempts with an inert phase and of attempts with a working phase,
    as a mean and within problem (an attempt's score less the mean score of the model's valid attempts at the problem)
  - for working phases measured on every instance, the score of the construction alone against the attempt's
  - the kinds of improvement among attempts with a phase

Validation: the reference programs' readings over the problems (expected: the trivial and standard programs have no
improvement phase, except the black box's standard program, which is a search; the strong ones have one that works or
has nothing to gain), and, when reader-labels/phase-labels.jsonl exists (labels none, inert, live or skip per side of
the reader sample, transcribed from the readers' notes), the instrument's reading against the readers'.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from evotaste import method
from evotaste.analysis.method import Boot, fig
from evotaste.open_tasks import census, phases
from evotaste.records import read_jsonl_gz

SEED = 20261129
READINGS = ("none", "working", "changed", "nothing to gain", "inert", "unknown")


def reading(r: dict) -> str:
    """One word for a record's reading: none (no improvement phase) or the phase's effect."""
    return "none" if r["phase"] is False else r["effect"] or "unknown"


def load(cfg: dict) -> dict:
    base = census.out_dir(cfg)
    out = {"problems": census.read_problems(cfg, report=True), "phases": {}}
    for label in [*cfg["models"], "references"]:
        if method.manifest_path(base, phases.STAGE, label).exists():
            out["phases"][label] = method.read_stage(base, phases.STAGE, label, phases.report_manifest(cfg, label))
    return out


def model_figures(problems: list[dict], records: list[dict], boot: Boot) -> dict:
    ids = [p["id"] for p in problems]
    row = {pid: k for k, pid in enumerate(ids)}
    family = np.array([p["family"] for p in problems])
    n = len(ids)

    def sums(rs, value=lambda r: 1.0):
        out = np.zeros(n)
        for r in rs:
            out[row[r["problem"]]] += value(r)
        return out

    mean = collections.defaultdict(list)
    for r in records:
        mean[r["problem"]].append(r["score"])
    mean = {p: float(np.mean(v)) for p, v in mean.items()}
    phase = [r for r in records if r["phase"]]
    groups = {"construction": [r for r in records if r["phase"] is False],
              "inert": [r for r in records if r["effect"] == "inert"],
              "working": [r for r in records if r["effect"] == "working"]}
    out = {}
    for scope in ["all", *sorted(set(family))]:
        mask = np.ones(n, bool) if scope == "all" else family == scope

        def ratio(num, den):
            return fig(boot.ratio(np.where(mask, num, 0), np.where(mask, den, 0)), int(np.where(mask, den, 0).sum()))

        valid, with_phase = sums(records), sums(phase)
        f = {"valid": int(valid[mask].sum()), "with_phase": ratio(with_phase, valid),
             "unknown": ratio(sums(records, lambda r: r["effect"] == "unknown"), valid),
             "effect": {e: ratio(sums(phase, lambda r, e=e: r["effect"] == e), with_phase) for e in phases.EFFECTS},
             "score": {g: ratio(sums(rs, lambda r: r["score"]), sums(rs)) for g, rs in groups.items()},
             "within": {g: ratio(sums(rs, lambda r: r["score"] - mean[r["problem"]]), sums(rs))
                        for g, rs in groups.items()},
             "kinds": dict(collections.Counter(k for r in phase if mask[row[r["problem"]]] for k in r["kinds"]))}
        # working phases measured on every instance: the attempt's score against its construction's alone
        measured = [r for r in groups["working"] if all("construction_score" in x for x in r["instances"])]
        f["working_measured"] = {"score": ratio(sums(measured, lambda r: r["score"]), sums(measured)),
                                 "construction": ratio(sums(measured, lambda r: float(np.mean(
                                     [x["construction_score"] for x in r["instances"]]))), sums(measured))}
        out[scope] = f
    return out


def references(records: list[dict]) -> dict:
    """Per reference program: how its readings are distributed over the problems."""
    return {kind: dict(collections.Counter(reading(r) for r in records if r["kind"] == kind))
            for kind in ("trivial", "standard", "strong")}


def readers(cfg: dict, records: dict) -> dict | None:
    """The instrument's reading of each side of the reader sample against the readers' label (none, inert, live,
    skip), when reader-labels/phase-labels.jsonl exists."""
    base = census.out_dir(cfg)
    path = base / "reader-labels" / "phase-labels.jsonl"
    if not path.exists():
        return None
    key = {k["reader_id"]: k for k in map(json.loads, (base / "reader-key.jsonl").read_text().splitlines())}
    pairs = {p["id"]: p for p in read_jsonl_gz(base / "pairs.jsonl.gz")}
    by = {(r["model"], r["problem"], r["sample"]): r for rs in records.values() for r in rs if "model" in r}
    table = collections.Counter()
    for label in map(json.loads, path.read_text().splitlines()):
        p = pairs[key[label["reader_id"]]["pair"]]
        side = p[label["side"]]
        r = by.get((side["model"], p["uid"], side["sample"]))
        table[(label["label"], reading(r) if r else "not measured")] += 1
    return {lab: {x: table[(lab, x)] for x in (*READINGS, "not measured")} for lab in ("none", "inert", "live", "skip")}


def figures(cfg: dict, data: dict, b: int) -> dict:
    problems = data["problems"]
    boot = Boot(np.array([p["family"] for p in problems]), b, SEED)
    out = {"models": {lbl: model_figures(problems, rs, boot) for lbl, rs in data["phases"].items()
                      if lbl != "references"}}
    if "references" in data["phases"]:
        out["references"] = references(data["phases"]["references"])
    out["readers"] = readers(cfg, data["phases"])
    return out


def _f(x: dict | None, pct: bool = False) -> str:
    if not x or x.get("value") is None:
        return "-"
    k, d = (100, 1) if pct else (1, 3)
    lo, hi = x["ci"]
    ci = "" if lo is None else f" ({lo * k:.{d}f} to {hi * k:.{d}f})"
    return f"{x['value'] * k:.{d}f}{'%' if pct else ''}{ci}"


def report(fg: dict) -> str:
    lines = ["Reading method mechanically: improvement phases of the census's valid attempts. Intervals: problem "
             "bootstrap within families.", ""]
    for lbl, by in fg["models"].items():
        lines.append(f"== {lbl}")
        for scope, f in by.items():
            e = f["effect"]
            lines.append(f"  {scope:13s} valid {f['valid']}: with a phase {_f(f['with_phase'], True)}; of those "
                         f"working {_f(e['working'], True)}, changed {_f(e['changed'], True)}, inert "
                         f"{_f(e['inert'], True)}, "
                         f"nothing to gain {_f(e['nothing to gain'], True)}, unknown {_f(e['unknown'], True)}; "
                         f"unknown among valid {_f(f['unknown'], True)}")
            s, w = f["score"], f["within"]
            m = f["working_measured"]
            lines.append(f"  {'':13s} score: construction only {_f(s['construction'])}, inert phase {_f(s['inert'])}, "
                         f"working phase {_f(s['working'])}; within problem: {_f(w['construction'])}, "
                         f"{_f(w['inert'])}, {_f(w['working'])}; working, measured on every instance (n "
                         f"{(m['score'] or {}).get('n', 0)}): {_f(m['score'])} against its construction alone "
                         f"{_f(m['construction'])}")
            if f["kinds"]:
                lines.append(f"  {'':13s} kinds: " + ", ".join(f"{k} {v}" for k, v in sorted(f["kinds"].items(),
                                                                                           key=lambda x: -x[1])))
        lines.append("")
    if "references" in fg:
        lines.append("== reference programs (readings over the problems)")
        for kind, c in fg["references"].items():
            lines.append(f"  {kind:9s} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda x: -x[1])))
        lines.append("")
    if fg.get("readers"):
        lines.append("== against the readers (reader sample, both sides; rows: the readers' label)")
        cols = (*READINGS, "not measured")
        lines.append(f"  {'':8s}" + "".join(f"{c:>16s}" for c in cols))
        for lab, row in fg["readers"].items():
            lines.append(f"  {lab:8s}" + "".join(f"{row[c]:16d}" for c in cols))
    return "\n".join(lines) + "\n"


def run(config: Path, families: str | None, out: Path | None, b: int) -> None:
    cfg = census.load_config(config, families)
    fg = figures(cfg, load(cfg), b)
    out = out or census.out_dir(cfg) / "analysis" / "phases"
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.json").write_text(json.dumps(fg, indent=1))
    text = report(fg)
    (out / "report.txt").write_text(text)
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--families")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    run(args.config, args.families, args.out, args.boot)


if __name__ == "__main__":
    main()
