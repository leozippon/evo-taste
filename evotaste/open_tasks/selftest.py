"""Self-test of the open-task families on the census's own problems (docs/dev/OPEN_TASKS_SPEC.md, "Self-test").

  python -m evotaste.open_tasks.selftest configs/open-tasks.yaml [--families F,G]

Builds the census's problems stage if it does not exist yet (the hidden instances and their anchors), then runs every
family's four reference programs in the sandbox on every hidden instance of every problem, exactly as an attempt is
scored, and checks on each problem: the trivial, standard and strong programs are valid and reproducible on every
instance and score within their bands (core.BANDS: about 0.3, 0.6 to 0.8, above 0.9), in that order; the invalid
program is invalid on every instance. Writes selftest.txt and selftest.json next to the problems and exits with status
1 when a check fails.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from evotaste import method
from evotaste.open_tasks import census, family
from evotaste.open_tasks.core import BANDS, KINDS, program_text
from evotaste.open_tasks.harness import Runner

log = logging.getLogger("evotaste.open_tasks.selftest")


def check(scores: dict[str, dict]) -> list[str]:
    """The failed checks of one problem, given each reference program's assessed attempt."""
    bad = []
    for kind in KINDS:
        a = scores[kind]
        lo, hi = BANDS[kind]
        if kind == "invalid":
            if any(x["status"] != "invalid" for x in a["instances"]) or a["score"] != 0:
                bad.append(f"invalid: statuses {[x['status'] for x in a['instances']]}")
            continue
        if not a["valid"]:
            bad.append(f"{kind}: {a['status']} ({[x['error'] for x in a['instances'] if x['error']][:1]})")
        if not lo <= a["score"] <= hi:
            bad.append(f"{kind}: score {a['score']:.3f} outside [{lo}, {hi}]")
    if not scores["invalid"]["score"] < scores["trivial"]["score"] < scores["standard"]["score"] \
            < scores["strong"]["score"]:
        bad.append("the scores are not in the order invalid < trivial < standard < strong")
    return bad


def run(cfg: dict) -> int:
    if not method.chunk_path(method.stage_dir(census.out_dir(cfg), "problems", None), 0).exists():
        census.run_problems(cfg)
    problems = census.read_problems(cfg, report=True)  # a check of the current code on the problems as they are
    runner = Runner(cfg["workers"], cfg["time_limit_s"], cfg["memory_mb"])
    try:
        assessed = runner.evaluate([(family(p["family"]), p, program_text(family(p["family"]), kind))
                                    for p in problems for kind in KINDS])
    finally:
        runner.close()
    rows, failures = [], 0
    for n, p in enumerate(problems):
        scores = dict(zip(KINDS, assessed[n * len(KINDS):(n + 1) * len(KINDS)]))
        bad = check(scores)
        failures += bool(bad)
        rows.append({"problem": p["id"], "scores": {k: round(scores[k]["score"], 4) for k in KINDS},
                     "max_cpu_s": {k: max([x["cpu_s"] for x in scores[k]["instances"]]
                                          + [scores[k]["repeat"]["cpu_s"]]) for k in KINDS},
                     "failures": bad})
    lines = [f"{'problem':42s} {'trivial':>8s} {'standard':>9s} {'strong':>7s} {'invalid':>8s} {'cpu strong':>11s}"]
    for r in rows:
        s = r["scores"]
        lines.append(f"{r['problem']:42s} {s['trivial']:8.3f} {s['standard']:9.3f} {s['strong']:7.3f} "
                     f"{s['invalid']:8.3f} {r['max_cpu_s']['strong']:10.2f}s" + ("  FAIL: " + "; ".join(r["failures"])
                                                                                  if r["failures"] else ""))
    lines.append("")
    lines.append(f"{'family':14s} {'trivial':>8s} {'standard (min-max)':>19s} {'strong (min-max)':>17s}")
    for name in cfg["families"]:
        mine = [r["scores"] for r in rows if r["problem"].startswith(name + "/")]
        std, strong = [s["standard"] for s in mine], [s["strong"] for s in mine]
        lines.append(f"{name:14s} {mine[0]['trivial']:8.3f} {min(std):9.3f} - {max(std):.3f} "
                     f"{min(strong):9.3f} - {max(strong):.3f}")
    lines.append(f"\n{len(rows)} problems, {failures} failing")
    base = census.out_dir(cfg)
    (base / "selftest.txt").write_text("\n".join(lines) + "\n")
    (base / "selftest.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))
    return 1 if failures else 0


def main(argv=None) -> None:
    from evotaste.worker import logged, setup_logging

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--families", help="comma-separated families of the config (under the census's smoke name)")
    args = ap.parse_args(argv)
    cfg = census.load_config(args.config, args.families)
    setup_logging(f"open-tasks-{cfg['name']}", "selftest")
    status = [0]

    def go():
        status[0] = run(cfg)

    logged(go)
    sys.exit(status[0])


if __name__ == "__main__":
    main()
