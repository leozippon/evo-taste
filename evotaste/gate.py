"""The usability gate of families (docs/design/refinement-run-proposal.md, "Families", step 2): whether the untrained
model's episodes on a family leave members room to differ. The gate is a census run (config.Census) of the families to
be judged, PROBLEMS fixed problems of each, played by the evaluation stage and judged here:

  python -m evotaste.worker prepare <gate>                                   # builds its problems, on CPU
  python -m evotaste.evaluate run <gate> --adapters base --episodes 8 [--shard i/n]
  python -m evotaste.gate report <gate> [--tag x8]                           # writes docs/gate/<gate>.yaml

The report gives per family the measures below and whether the family passes; it is the input of the draw
(evotaste.open_tasks.draw). An episode's score is the hidden reward of the program it returns (episode.returned).

  at_given  share of episodes whose score is at most the given program's plus GIVEN_MARGIN (0.31). A score test, not
            a turn test: an episode that counts a later program scoring no better also ends at the given program
  turn_0    share of episodes that return the given program itself (no threshold)
  top       share of episodes whose score is at least 1 - TOP_MARGIN (0.98), within 0.02 of the reference
  spread    one pooled sample standard deviation per family: of all its episodes' scores less their problem's mean,
            divisor N - 1 with N the family's episodes (not a mean of per-problem deviations)
  flat      over every program of turns 1 to 4 of every episode, returned or not, the given program excluded, that is
            valid (a hidden reward above 0, not the record's `valid` flag): the share at its problem's most common
            score. A problem's most common score is the most frequent of its valid rewards rounded to FLAT_DECIMALS
            decimals (0.01), a tie going to the lowest, and a program is at it when its unrounded reward is within
            FLAT_MARGIN (0.02) of it. Pooled: the family's programs at their problem's most common score over its valid
            programs. A family without a valid program has no figure and fails
  no_valid_result  share of turns 1 to 4 whose answer gives no valid result: cut off, no program, crash, late
            or an invalid result (no threshold)

A family passes when at_given <= AT_GIVEN_MAX, top <= TOP_MAX, spread >= SPREAD_MIN and flat <= FLAT_MAX. The
thresholds were set on the 27B's census of the long run's training and selection families, at EPISODES episodes of
each of PROBLEMS problems per family, and the report refuses an evaluation of another shape or of an adapter.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import yaml

from evotaste import config, episode, evaluate, paths
from evotaste.open_tasks.core import TRIVIAL_SCORE
from evotaste.open_tasks.draw import GATES
from evotaste.records import atomic_write

EPISODES, PROBLEMS = 8, 4  # episodes of each problem, problems of each family
GIVEN_MARGIN, TOP_MARGIN, FLAT_MARGIN, FLAT_DECIMALS = 0.01, 0.02, 0.02, 2
AT_GIVEN_MAX, TOP_MAX, SPREAD_MIN, FLAT_MAX = 0.75, 0.50, 0.05, 0.75
SLACK = 1e-9  # binary rounding: 0.3 + 0.01 is not exactly 0.31, and a score of 0.31 is at the given program


def _share(flags) -> float:
    flags = list(flags)
    return sum(flags) / len(flags)


def measures(records: list[dict]) -> dict[str, dict]:
    """Per family, in the order of their names, the measures of its episodes' turn records (episode.play) and whether
    it passes."""
    out = {}
    for name in sorted({r["family"] for r in records}):
        turns = [r for r in records if r["family"] == name]
        returned = episode.returned(turns)
        means = {p: sum(r["reward"] for r in returned if r["problem"] == p) / sum(r["problem"] == p for r in returned)
                 for p in {r["problem"] for r in returned}}
        programs = [r for r in turns if r["turn"] > 0]
        valid = [r for r in programs if r["reward"] > 0]
        common = 0
        for p in {r["problem"] for r in valid}:
            rewards = [r["reward"] for r in valid if r["problem"] == p]
            seen = Counter(round(x, FLAT_DECIMALS) for x in rewards)
            mode = min(v for v, c in seen.items() if c == max(seen.values()))
            common += sum(abs(x - mode) <= FLAT_MARGIN + SLACK for x in rewards)
        m = {"at_given": _share(r["reward"] <= TRIVIAL_SCORE + GIVEN_MARGIN + SLACK for r in returned),
             "turn_0": _share(r["turn"] == 0 for r in returned),
             "top": _share(r["reward"] >= 1 - TOP_MARGIN - SLACK for r in returned),
             "spread": math.sqrt(sum((r["reward"] - means[r["problem"]]) ** 2 for r in returned) / (len(returned) - 1)),
             "flat": common / len(valid) if valid else None,
             "no_valid_result": 1 - len(valid) / len(programs)}
        m["pass"] = (m["at_given"] <= AT_GIVEN_MAX and m["top"] <= TOP_MAX and m["spread"] >= SPREAD_MIN
                     and m["flat"] is not None and m["flat"] <= FLAT_MAX)
        out[name] = m
    return out


def report(run_dir: Path, tag: str) -> Path:
    """Write docs/gate/<run>.yaml from the run's complete evaluation `tag`: what was played, the thresholds, and per
    family its measures (rounded to 4 decimals) and verdict. The same records give the same bytes."""
    summary, records = evaluate.read(run_dir, tag)
    if list(summary["adapters"]) != ["base"] or summary["episodes"] != EPISODES:
        raise SystemExit(f"{run_dir.name} {tag}: the gate judges the base model's {EPISODES} episodes of each problem; "
                         f"this evaluation has {list(summary['adapters'])} and {summary['episodes']}")
    problems = Counter(f for f, _ in {(r["family"], r["problem"]) for r in records})
    odd = sorted(f for f, n in problems.items() if n != PROBLEMS)
    if odd:
        raise SystemExit(f"{run_dir.name} {tag}: the gate judges {PROBLEMS} problems of each family; {odd} differ")
    e = summary["episode"]
    model = config.load(run_dir / "config.yaml").model
    out = {"run": run_dir.name, "tag": tag, "model": model, "scoring": summary["scoring"],
           "problems_sha256": summary["problems_sha256"], "episodes": EPISODES, "problems": PROBLEMS,
           "episode": {k: e[k] for k in ("turns", "max_tokens", "context", "system")},
           "thresholds": {"at_given": AT_GIVEN_MAX, "top": TOP_MAX, "spread": SPREAD_MIN, "flat": FLAT_MAX},
           "families": {name: {k: v if isinstance(v, bool) or v is None else round(v, 4) for k, v in m.items()}
                        for name, m in measures(records).items()}}
    path = GATES / f"{run_dir.name}.yaml"
    atomic_write(path, yaml.safe_dump(out, sort_keys=False, width=1000).encode())
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="write docs/gate/<gate>.yaml from the gate's evaluation")
    r.add_argument("run_dir", type=paths.run, metavar="gate")
    r.add_argument("--tag", default=f"x{EPISODES}", help="the evaluation's tag (default x8)")
    args = ap.parse_args(argv)
    path = report(args.run_dir, args.tag)
    failed = [n for n, m in yaml.safe_load(path.read_text())["families"].items() if not m["pass"]]
    print(f"summary: {path} written; failed: {', '.join(failed) or 'none'}", flush=True)


if __name__ == "__main__":
    main()
