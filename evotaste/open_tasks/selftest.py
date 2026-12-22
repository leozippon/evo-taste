"""Self-test of the open-task families: their own reference programs on problems, scored as attempts are.

  python -m evotaste.open_tasks.selftest --run <name> [--steps K] [--families F,G]   a prepared run's own problems
  python -m evotaste.open_tasks.selftest [--families F,G] [--draws N] [--seed S] [--blind] [--builders N]
                                                                            problems from development seeds

With --run, the problems are the run's: its fixed set and its first K stream steps (default 0), of every family they
hold whatever its role, or of the families named. This is the check that the reference programs land where they should
on every problem in use. Without it, for every registered training
and selection family (or those named, also families without a role yet, open_tasks.unassigned()): a problem of each of
its fixed settings and of N settings drawn from its ranges where it has ranges (default 4), built from the development
seed S (a word; default `selftest`), never a run's; a family's author sees there how its bands hold on fresh instances
(a setting's score moves by a few hundredths with its instances, so a setting near a band's edge can leave it by its
draw).

Every family's four reference programs are run in the sandbox on every hidden instance of every problem, exactly as an
attempt is scored, and each problem is checked: the trivial, standard and strong programs are valid and reproducible on
every instance and score within their bands (core.BANDS: about 0.3, 0.6 to 0.8, above 0.9), in that order; the invalid
program is invalid on every instance. Prints a line per problem and each family's bands, and exits with status 1 when a
check fails.

A blind family is refused unless --blind is given, which adds the blind families (or admits the ones named) under the
seal open_tasks.REFERENCES: this process and its builders may then build their problems, from development seeds, and
run their own reference programs, and nothing else can run on them; no model has any part in it, and nothing is kept.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from evotaste import open_tasks, paths
from evotaste.open_tasks import families, family, problems
from evotaste.open_tasks.core import BANDS, KINDS
from evotaste.open_tasks.harness import references
from evotaste.seeds import stable_seed

SEED = "selftest"  # the default development seed: a word, where a run's seeds are numbers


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


def jobs(names: list[str], draws: int, seed: str = SEED) -> list[tuple]:
    """The build jobs: every fixed setting of the families, and `draws` drawn settings of each family that has ranges
    (every training family has; the stream draws from them)."""
    out = problems.fixed_jobs(seed, names)
    for name in names:
        if hasattr(open_tasks.module(name), "draw"):
            for k in range(draws):
                params = problems.draw_setting(name, random.Random(stable_seed("open-tasks-selftest", seed, name, k)))
                out.append((f"{name}/draw-{k}", name, None, params, "open-tasks-selftest", (seed, name, k)))
    return out


def run(built: list[dict]) -> int:
    """The reference programs on the given problems: prints the table and returns the number of failing problems."""
    assessed = references([(family(p["family"]), p) for p in built])
    failures, by_family = 0, {}
    print(f"{'problem':42s} {'trivial':>8s} {'standard':>9s} {'strong':>7s} {'invalid':>8s} {'cpu strong':>11s}")
    for p, scores in zip(built, assessed):
        bad = check(scores)
        failures += bool(bad)
        s = {k: scores[k]["reward"] for k in KINDS}
        cpu = max([x["cpu_s"] for x in scores["strong"]["instances"]] + [scores["strong"]["repeat"]["cpu_s"]])
        by_family.setdefault(p["family"], []).append(s | {"cpu": cpu, "failed": bool(bad)})
        print(f"{p['id']:42s} {s['trivial']:8.3f} {s['standard']:9.3f} {s['strong']:7.3f} {s['invalid']:8.3f} "
              f"{cpu:10.2f}s" + ("  FAIL: " + "; ".join(bad) + f"  {p['params']}" if bad else ""))
    print(f"\n{'family':24s} {'role':9s} {'problems':>8s} {'failing':>7s} {'trivial':>8s} "
          f"{'standard min mean max':>22s} {'strong min mean max':>22s} {'cpu strong':>10s}")
    for name, rows in by_family.items():
        def band(kind):
            xs = [r[kind] for r in rows]
            return f"{min(xs):8.3f} {sum(xs) / len(xs):6.3f} {max(xs):6.3f}"
        role = open_tasks.roles().get(name, "none")
        print(f"{name:24s} {role:9s} {len(rows):8d} {sum(r['failed'] for r in rows):7d} {rows[0]['trivial']:8.3f}"
              f" {band('standard')} {band('strong')} {max(r['cpu'] for r in rows):9.2f}s")
    print(f"\n{len(built)} problems, {failures} failing")
    return failures


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=paths.run, help="a prepared run's name: its fixed problems and its first --steps "
                                                 "stream steps")
    ap.add_argument("--steps", type=int, default=0, help="with --run: stream steps to include")
    ap.add_argument("--families", help="comma-separated families (default: with --run every family the run's problems "
                                       "hold, without it every registered training and selection family)")
    ap.add_argument("--draws", type=int, default=4, help="without --run: drawn settings per family that has ranges")
    ap.add_argument("--seed", default=SEED, help="without --run: the development seed, a word (default %(default)s)")
    ap.add_argument("--blind", action="store_true", help="without --run: also the blind families, their own reference "
                                                         "programs only")
    ap.add_argument("--builders", type=int, default=problems.WORKERS, help="processes that build problems at a time")
    args = ap.parse_args(argv)
    seal = None
    if args.blind:
        if args.run is not None:
            raise SystemExit("--blind is for problems from development seeds: a run's problems hold no blind family")
        seal = open_tasks.REFERENCES
        open_tasks.unseal(seal)
    named = args.families.split(",") if args.families else None
    for name in named or ():
        family(name)  # refuses a blind or unknown family before anything is built
    if args.run is None:
        if args.seed.lstrip("-").isdigit():
            raise SystemExit("--seed is a word: numbers are the seeds of runs")
        names = named or families() + (families("blind") if args.blind else [])
        built = list(problems.build(jobs(names, args.draws, args.seed), seal, args.builders))
    else:
        built = [*problems.fixed(args.run)]
        for t in range(args.steps):
            built += problems.stream(args.run, t)
        if named:
            built = [p for p in built if p["family"] in named]
    sys.exit(1 if run(built) else 0)


if __name__ == "__main__":
    main()
