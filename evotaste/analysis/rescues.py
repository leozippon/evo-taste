"""Analysis of the rescue census (evotaste/rescues.py; docs/dev/SCALE_NOTES.md, "Rescues").

  python -m evotaste.analysis.rescues results/method/<run> [--out DIR] [--boot 1000]

For every model with rescue records: on its selected items, accuracy under `different`, under `again` and of a plain
resample (the leave-one-out pass rate of its other attempts), the paired differences different - again and
again - resample, the share of items without a plain success (0 of 7) that each prompted condition solves at least once,
and answer lengths; overall, by domain and by census stratum. By the model's own stratum (from all its attempts, the
shown one included) only the two prompted conditions are compared: that stratum selects on the very attempts the
resample estimate is made of (its frontier has a resample rate of 0 by construction). Intervals: item bootstrap within
domain x census stratum. Writes report.txt and figures.json to DIR (default <run>/rescues/analysis).
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from evotaste import method, rescues
from evotaste.analysis.method import STRATA, Boot, _fmt, fig
from evotaste.tasks import stratum_of

DOMAINS = method.DOMAINS


def model_table(attempts: list[dict], records: list[dict]) -> dict[str, np.ndarray]:
    """Per selected item (in first-seen order of the rescue records): accuracy and mean tokens under each condition,
    the leave-one-out passes and attempts, the plain attempts' mean tokens, and the model's own passes of all
    attempts."""
    by_item = collections.defaultdict(list)
    for r in attempts:
        by_item[r["uid"]].append(r)
    cond = collections.defaultdict(lambda: collections.defaultdict(list))
    shown = {}
    for r in records:
        cond[r["uid"]][r["condition"]].append(r)
        if shown.setdefault(r["uid"], r["shown"]) != r["shown"]:
            raise ValueError(f"{r['uid']}: records show different attempts")
    uids = list(shown)
    out = {"uid": np.array(uids)}
    for c in rescues.CONDITIONS:
        if any(not cond[u][c] for u in uids):
            raise SystemExit(f"condition {c} is missing for some items")
        out[c] = np.array([np.mean([r["reward"] for r in cond[u][c]]) for u in uids])
        out[f"{c}_any"] = np.array([float(any(r["reward"] == 1 for r in cond[u][c])) for u in uids])
        out[f"{c}_tokens"] = np.array([np.mean([r["completion_tokens"] for r in cond[u][c]]) for u in uids])
    loo = [rescues.leave_one_out(by_item[u], shown[u]) for u in uids]
    out["loo_passes"] = np.array([p for p, _ in loo], float)
    out["loo_n"] = np.array([n for _, n in loo], float)
    out["resample"] = out["loo_passes"] / out["loo_n"]
    out["resample_tokens"] = np.array([np.mean([r["completion_tokens"] for r in by_item[u] if r["sample"] != shown[u]])
                                       for u in uids])
    out["own_passes"] = np.array([sum(r["reward"] == 1 for r in by_item[u]) for u in uids])
    out["own_samples"] = np.array([len(by_item[u]) for u in uids])
    out["think_tags"] = np.array(sum(bool(r.get("think_tag")) for r in records))
    return out


def figures_of(t: dict, items: dict, boot_draws: int) -> dict:
    domain = np.array([items[u]["domain"] for u in t["uid"]])
    census = np.array([stratum_of(items[u]["passes"], items[u]["samples"]) for u in t["uid"]])
    own = np.array([stratum_of(p, n) for p, n in zip(t["own_passes"], t["own_samples"])])
    boot = Boot(np.char.add(np.char.add(domain, "/"), census), boot_draws)

    def mean(x, m):
        return boot.ratio(x * m, m.astype(float))

    def block(m, resample=True):
        d, a = mean(t["different"], m), mean(t["again"], m)
        out = {"items": int(m.sum()), "different": fig(d), "again": fig(a), "different - again": fig(d - a)}
        if resample:
            r = mean(t["resample"], m)
            out |= {"resample": fig(r), "again - resample": fig(a - r), "different - resample": fig(d - r)}
        return out

    scopes = {"all": np.ones(len(domain), bool)} | {f"domain {x}": domain == x for x in DOMAINS} | {
        f"census {s}": census == s for s in STRATA}
    res = {k: block(m) for k, m in scopes.items()}
    res |= {f"own {s}": block(own == s, resample=False) for s in STRATA}
    none = t["loo_passes"] == 0
    res["no plain success (0 of the other attempts)"] = {
        "items": int(none.sum()), "different solves at least once": fig(mean(t["different_any"], none)),
        "again solves at least once": fig(mean(t["again_any"], none)),
        "difference": fig(mean(t["different_any"], none) - mean(t["again_any"], none))}
    res["tokens"] = {c: fig(mean(t[f"{c}_tokens"], np.ones(len(domain), bool)))
                     for c in (*rescues.CONDITIONS, "resample")}
    res["think tags (kept)"] = {"samples": int(t["think_tags"])}
    return res


def run(base: Path, out: Path | None, boot_draws: int) -> None:
    items = {r["uid"]: r for r in method.read_items(base)}
    labels = sorted(p.name for p in (base / "rescues").iterdir() if (p / "manifest.json").exists())
    figures = {}
    for label in labels:
        stored = method.stored_manifest(base, "rescues", label)
        attempts_manifest = method.stored_manifest(base, "attempts", label)
        if stored["upstream"][f"attempts/{label}"] != attempts_manifest["sha256"]:
            raise SystemExit(f"rescues of {label} were made from other attempts than those on disk")
        t = model_table(method.read_stage(base, "attempts", label), method.read_stage(base, "rescues", label))
        figures[label] = figures_of(t, items, boot_draws)
    out = out or base / "rescues" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.json").write_text(json.dumps(figures, indent=1))
    lines = [f"Rescue census {base}: models {', '.join(labels)}. Accuracy on items whose designated attempt was wrong "
             "(not cut off); resample = pass rate of the model's other attempts. Intervals: 95% item bootstrap.", ""]
    for label, res in figures.items():
        lines.append(label)
        for scope, v in res.items():
            lines.append(f"  {scope:<46} " + "; ".join(f"{k} {_fmt(f) if isinstance(f, dict) else f}"
                                                       for k, f in v.items()))
        lines.append("")
    text = "\n".join(lines)
    (out / "report.txt").write_text(text)
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    run(args.base, args.out, args.boot)


if __name__ == "__main__":
    main()
