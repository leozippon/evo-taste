"""Self-test of the open-task families: their reference programs on problems, scored as attempts are.

  python -m evotaste.open_tasks.selftest --run runs/<name> [--steps K]     a prepared run's own problems
  python -m evotaste.open_tasks.selftest [--families F,G] [--draws N]      problems from development seeds

With --run, the problems are the run's: its fixed set and its first K stream steps (default 0). This is the check
that the reference programs land where they should on every problem in use. Without it, for every registered training
and selection family (or those named): a problem of each of its fixed settings and, for a training family, of N
settings drawn from its ranges (default 4), built from development seeds, never a run's; a family's author sees there
how its bands hold on fresh instances (a setting's score moves by a few hundredths with its instances, so a setting
near a band's edge can leave it by its draw).

Every family's four reference programs are run in the sandbox on every hidden instance of every problem, exactly as an
attempt is scored, and each problem is checked: the trivial, standard and strong programs are valid and reproducible on
every instance and score within their bands (core.BANDS: about 0.3, 0.6 to 0.8, above 0.9), in that order; the invalid
program is invalid on every instance. Prints a line per problem and the range of scores per family, and exits with
status 1 when a check fails. A blind family is refused.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from evotaste.open_tasks import families, family, problems
from evotaste.open_tasks.core import BANDS, KINDS, program_text
from evotaste.open_tasks.harness import evaluate
from evotaste.records import read_jsonl_gz
from evotaste.seeds import stable_seed

SEED = "selftest"  # the development seed: no run's problems come from it


def check(scores: dict[str, dict]) -> list[str]:
    """The failed checks of one problem, given each reference program's assessed attempt."""
    bad = []
    for kind in KINDS:
        a = scores[kind]
        lo, hi = BANDS[kind]
        if kind == "invalid":
            if any(x["status"] != "invalid" for x in a["instances"]) or a["reward"] != 0:
                bad.append(f"invalid: statuses {[x['status'] for x in a['instances']]}")
            continue
        if not a["valid"]:
            bad.append(f"{kind}: {a['status']} ({[x['error'] for x in a['instances'] if x['error']][:1]})")
        if not lo <= a["reward"] <= hi:
            bad.append(f"{kind}: score {a['reward']:.3f} outside [{lo}, {hi}]")
    if not scores["invalid"]["reward"] < scores["trivial"]["reward"] < scores["standard"]["reward"] \
            < scores["strong"]["reward"]:
        bad.append("the scores are not in the order invalid < trivial < standard < strong")
    return bad


def jobs(names: list[str], draws: int) -> list[tuple]:
    """The build jobs: every fixed setting of the families, and `draws` drawn settings of each training family."""
    out = problems.fixed_jobs(SEED, names)
    for name in names:
        if name in families("training"):
            for k in range(draws):
                params = problems.draw_setting(name, random.Random(stable_seed("open-tasks-selftest", SEED, name, k)))
                out.append((f"{name}/draw-{k}", name, None, params, "open-tasks-selftest", (SEED, name, k)))
    return out


def run(built: list[dict]) -> int:
    """The reference programs on the given problems: prints the table and returns the number of failing problems."""
    assessed = evaluate([(family(p["family"]), p, program_text(family(p["family"]), kind))
                         for p in built for kind in KINDS])
    failures, by_family = 0, {}
    print(f"{'problem':42s} {'trivial':>8s} {'standard':>9s} {'strong':>7s} {'invalid':>8s} {'cpu strong':>11s}")
    for n, p in enumerate(built):
        scores = dict(zip(KINDS, assessed[n * len(KINDS):(n + 1) * len(KINDS)]))
        bad = check(scores)
        failures += bool(bad)
        s = {k: scores[k]["reward"] for k in KINDS}
        cpu = max([x["cpu_s"] for x in scores["strong"]["instances"]] + [scores["strong"]["repeat"]["cpu_s"]])
        by_family.setdefault(p["family"], []).append(s)
        print(f"{p['id']:42s} {s['trivial']:8.3f} {s['standard']:9.3f} {s['strong']:7.3f} {s['invalid']:8.3f} "
              f"{cpu:10.2f}s" + ("  FAIL: " + "; ".join(bad) + f"  {p['params']}" if bad else ""))
    print(f"\n{'family':24s} {'trivial':>8s} {'standard (min-max)':>19s} {'strong (min-max)':>17s}")
    for name, rows in by_family.items():
        std, strong = [s["standard"] for s in rows], [s["strong"] for s in rows]
        print(f"{name:24s} {rows[0]['trivial']:8.3f} {min(std):9.3f} - {max(std):.3f} {min(strong):9.3f} - "
              f"{max(strong):.3f}")
    print(f"\n{len(built)} problems, {failures} failing")
    return failures


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="a prepared run: its fixed problems and its first --steps stream steps")
    ap.add_argument("--steps", type=int, default=0, help="with --run: stream steps to include")
    ap.add_argument("--families", help="comma-separated families (default: every registered training and selection "
                                       "family)")
    ap.add_argument("--draws", type=int, default=4, help="without --run: drawn settings per training family")
    args = ap.parse_args(argv)
    names = args.families.split(",") if args.families else families()
    for name in names:
        family(name)  # refuses a blind or unknown family before anything is built
    if args.run is None:
        built = list(problems.build(jobs(names, args.draws)))
    else:
        built = [*problems.fixed(args.run)]
        for t in range(args.steps):
            built += problems.stream(args.run, t, len(read_jsonl_gz(problems.step_path(args.run, t))))
        built = [p for p in built if p["family"] in names]
    sys.exit(1 if run(built) else 0)


if __name__ == "__main__":
    main()
