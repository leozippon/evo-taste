"""Analysis of the method comparison of trained members (evotaste/method_eval.py).

  python -m evotaste.analysis.method_eval configs/method-eval/<name>.yaml [--labels FILE ...] [--boot 1000]

On the judged pairs, both on all pairs and on pairs where both sides derive their answers: the share judged `different`
and `variant or different` by kind (member-base, sibling, cousin, base-base) and by arm; each kind's paired difference
from the base-base floor on the items both have; and member-base for one arm against another within each lineage,
paired over items and lineages. With reader label files, agreement with the judge and reader-calibrated shares
(evotaste.analysis.method.reader_calibration). Intervals: item bootstrap within domains. Writes report.txt and
figures.json to <out>/analysis.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np

from evotaste import method, method_eval
from evotaste.analysis.method import Boot, _fmt, calibrated_shares, fig, reader_calibration, readers

VIEWS = ("all pairs", "both sides derive")


def usable(r: dict, view: str) -> bool:
    return r["parsed"] and (view == "all pairs" or (r["derives_a"] is True and r["derives_b"] is True))


def per_item(records: list[dict], index: dict[str, int], view: str) -> dict[str, np.ndarray]:
    """Per item: usable pairs, and those judged different, variant or different, and each verdict."""
    n = len(index)
    out = {k: np.zeros(n) for k in ("pairs", "different", "variant_or_different", *method.RELATIONS)}
    for r in records:
        if usable(r, view):
            i = index[r["uid"]]
            out["pairs"][i] += 1
            out["different"][i] += r["relation"] == "different"
            out["variant_or_different"][i] += r["relation"] != "same"
            out[r["relation"]][i] += 1
    return out


def figures(cfg: dict, records: list[dict], boot_draws: int, labels: list[Path]) -> dict:
    uids = sorted({r["uid"] for r in records})
    index = {u: i for i, u in enumerate(uids)}
    domain = {r["uid"]: r["domain"] for r in records}
    boot = Boot(np.array([domain[u] for u in uids]), boot_draws)
    calibration = reader_calibration(Path(cfg["out"]) / "reader-key.jsonl", labels, boot_draws) if labels else None
    groups = {kind: [r for r in records if r["kind"] == kind] for kind in method_eval.KINDS}
    arms = sorted({m["arm"] for m in cfg["members"].values()})
    for kind in ("member-base", "cousin"):
        for arm in arms:
            groups[f"{kind} {arm}"] = [r for r in groups[kind] if r.get("arm") == arm]
    out = {}
    for view in VIEWS:
        res = {}
        counts = {g: per_item(rs, index, view) for g, rs in groups.items()}
        floor = counts["base-base"]
        for g, c in counts.items():
            has = c["pairs"] > 0
            block = {"pairs": int(c["pairs"].sum()), "items": int(has.sum()),
                     "different": fig(boot.ratio(c["different"], c["pairs"])),
                     "variant_or_different": fig(boot.ratio(c["variant_or_different"], c["pairs"]))}
            if g != "base-base":
                both = has & (floor["pairs"] > 0)
                k = boot.ratio(c["different"] * both, c["pairs"] * both)
                f = boot.ratio(floor["different"] * both, floor["pairs"] * both)
                block["different - base-base floor (shared items)"] = fig(k - f, int(both.sum()))
            if calibration:
                block["reader-calibrated"] = calibrated_shares(boot, c, calibration)
            res[g] = block
        # member-base of one arm against another within each lineage, paired over (lineage, item)
        lineages = sorted({m["lineage"] for m in cfg["members"].values()})
        for a1, a2 in itertools.combinations(arms, 2):
            diffs, per_lineage = [], {}
            for lin in lineages:
                m1 = [m for m, v in cfg["members"].items() if v["lineage"] == lin and v["arm"] == a1]
                m2 = [m for m, v in cfg["members"].items() if v["lineage"] == lin and v["arm"] == a2]
                if not (m1 and m2):
                    continue
                c1 = per_item([r for r in groups["member-base"] if r["unit"] in m1], index, view)
                c2 = per_item([r for r in groups["member-base"] if r["unit"] in m2], index, view)
                both = (c1["pairs"] > 0) & (c2["pairs"] > 0)
                d = np.where(both, c1["different"] / np.maximum(c1["pairs"], 1)
                             - c2["different"] / np.maximum(c2["pairs"], 1), 0)
                diffs.append((d, both))
                per_lineage[lin] = fig(boot.ratio(d, both), int(both.sum()))
            if diffs:
                num, den = sum(d for d, _ in diffs), sum(b.astype(float) for _, b in diffs)
                res[f"member-base different, {a1} - {a2} (paired over lineages and items)"] = {
                    "all lineages": fig(boot.ratio(num, den), int(den.sum())), **per_lineage}
        out[view] = res
    if calibration:
        out["readers"] = readers(Path(cfg["out"]), labels) | {"confirmation": calibration["table"]}
    return out


def run(config: Path, labels: list[Path], boot_draws: int) -> None:
    cfg = method_eval.load_config(config)
    out = Path(cfg["out"])
    records = method.read_stage(out, "judge", expected=method_eval.manifest(cfg, "judge"))
    figs = figures(cfg, records, boot_draws, labels)
    (out / "analysis").mkdir(parents=True, exist_ok=True)
    (out / "analysis" / "figures.json").write_text(json.dumps(figs, indent=1))
    kinds = collections.Counter(r["kind"] for r in records)
    lines = [f"Method comparison {cfg['run']} ({', '.join(cfg['tags'])}): {len(records)} judged pairs {dict(kinds)}, "
             f"{sum(not r['parsed'] for r in records)} unparsed. Intervals: 95% item bootstrap.", ""]
    for view in VIEWS:
        lines.append(f"{view}")
        for g, block in figs[view].items():
            lines.append(f"  {g:<44} " + "; ".join(f"{k} {_fmt(v) if isinstance(v, dict) and 'value' in v else v}"
                                                  for k, v in block.items()))
        lines.append("")
    if "readers" in figs:
        lines.append(f"readers: {figs['readers']}")
    text = "\n".join(lines) + "\n"
    (out / "analysis" / "report.txt").write_text(text)
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--labels", type=Path, nargs="*", default=[])
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    run(args.config, args.labels, args.boot)


if __name__ == "__main__":
    main()
