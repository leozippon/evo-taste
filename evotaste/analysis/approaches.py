"""Analysis of the approach census (evotaste/approaches.py; docs/dev/SCALE_NOTES.md, "Approaches").

  python -m evotaste.analysis.approaches configs/approaches.yaml [--out DIR] [--boot 1000]

Per model, overall, by domain and (descriptively) by the model's own stratum in the run: approaches proposed per item;
accuracy of the guided solutions against the item's plain pass rate (its 8 attempts in the run; the items are drawn by
domain only, so the comparison is unbiased); the share of items whose correct guided solutions include a pair judged
`different` with both sides deriving their answer, and the share where a correct guided solution is `different` from
the first correct plain attempt; how often the solution by the first proposed approach is the plain attempt's method;
guided against plain length; and the share of guided solutions that do not read as ordinary answers (they say they were
given an approach or refer to another solution; a lexical screen, with examples). A model whose stages are incomplete
is reported as far as they go. Intervals: item bootstrap within domain x census stratum. Writes report.txt and
figures.json to DIR (default <run>/approaches/analysis).
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from evotaste import approaches, method
from evotaste.analysis.method import STRATA, Boot, _fmt, fig
from evotaste.tasks import stratum_of


def _stage(base: Path, stage: str, label: str) -> list[dict] | None:
    try:
        return method.read_stage(base, f"approaches/{stage}", label)
    except SystemExit:  # not run, or not finished (stopped by the stop-file)
        return None


def model_figures(items: list[dict], attempts: list[dict], proposals, solved, judged, boot_draws: int) -> dict:
    uids = [r["uid"] for r in items]
    index = {u: i for i, u in enumerate(uids)}
    n = len(uids)
    domain = np.array([r["domain"] for r in items])
    census = np.array([stratum_of(r["passes"], r["samples"]) for r in items])
    plain = collections.defaultdict(list)
    for r in attempts:
        plain[r["uid"]].append(r)
    plain_acc = np.array([np.mean([r["reward"] for r in plain[u]]) for u in uids])
    plain_tokens = np.array([np.mean([r["completion_tokens"] for r in plain[u]]) for u in uids])
    own = np.array([stratum_of(sum(r["reward"] == 1 for r in plain[u]), len(plain[u])) for u in uids])
    boot = Boot(np.char.add(np.char.add(domain, "/"), census), boot_draws)
    scopes = {"all": np.ones(n, bool)} | {f"domain {d}": domain == d for d in method.DOMAINS} | {
        f"own {s}": own == s for s in STRATA}

    def share(num, den, m):
        return fig(boot.ratio(np.asarray(num, float) * m, np.asarray(den, float) * m), int((np.asarray(den) * m).sum()))

    out = {}
    if proposals is not None:
        count = np.zeros(n)
        unparsed = 0
        for r in proposals:
            count[index[r["uid"]]] = len(r["approaches"]) if r["parsed"] else 0
            unparsed += not r["parsed"]
        out["proposed"] = {k: share(count, np.ones(n), m) for k, m in scopes.items()} | {
            "unparsed": unparsed, "distribution": {str(k): int((count == k).sum()) for k in range(4)}}
    if solved is not None:
        acc_sum, acc_n, tok_sum = np.zeros(n), np.zeros(n), np.zeros(n)
        flagged, examples, tags = 0, [], 0
        for r in solved:
            i = index[r["uid"]]
            acc_sum[i] += r["reward"]
            acc_n[i] += 1
            tok_sum[i] += r["completion_tokens"]
            phrase = approaches.not_stand_alone(r["text"])
            tags += bool(r.get("think_tag"))
            if phrase:
                flagged += 1
                if len(examples) < 6:
                    examples.append(f"{r['uid']} approach {r['sample']}: ...{phrase}...")
        has = acc_n > 0
        guided = np.where(has, acc_sum / np.maximum(acc_n, 1), 0)
        guided_tokens = np.where(has, tok_sum / np.maximum(acc_n, 1), 0)
        out["accuracy"] = {}
        for k, m in scopes.items():
            m = m & has
            g, p = boot.ratio(guided * m, m), boot.ratio(plain_acc * m, m)
            gt, pt = boot.ratio(guided_tokens * m, m), boot.ratio(plain_tokens * m, m)
            out["accuracy"][k] = {"items": int(m.sum()), "guided": fig(g), "plain": fig(p),
                                  "guided - plain": fig(g - p), "guided tokens": fig(gt), "plain tokens": fig(pt)}
        out["stand_alone"] = {"guided solutions": len(solved), "not standing alone": flagged,
                              "share": round(flagged / len(solved), 4) if solved else None, "examples": examples,
                              "think tags (kept)": tags}
    if judged is not None:
        def ok(r):
            return r["parsed"] and r["derives_a"] is True and r["derives_b"] is True

        guided_pairs, guided_diff = np.zeros(n), np.zeros(n)
        plain_pairs, plain_diff = np.zeros(n), np.zeros(n)
        first_n, first_same, first_sv = np.zeros(n), np.zeros(n), np.zeros(n)
        for r in judged:
            i = index[r["uid"]]
            if not ok(r):
                continue
            different = r["relation"] == "different"
            if r["kind"] == "guided":
                guided_pairs[i] += 1
                guided_diff[i] += different
            else:
                plain_pairs[i] += 1
                plain_diff[i] += different
                k = r["a"]["sample"] if r["a"]["stage"] == "guided" else r["b"]["sample"]
                if k == 0:
                    first_n[i], first_same[i], first_sv[i] = 1, r["relation"] == "same", r["relation"] != "different"
        out["judged"] = {}
        for k, m in scopes.items():
            out["judged"][k] = {
                "items with a deriving pair of correct guided solutions, some judged different":
                    share(guided_diff > 0, guided_pairs > 0, m),
                "of all items": share(guided_diff > 0, np.ones(n), m),
                "items with a correct guided solution judged different from the plain attempt":
                    share(plain_diff > 0, plain_pairs > 0, m),
                "of all items (plain)": share(plain_diff > 0, np.ones(n), m),
                "first approach judged same as the plain attempt": share(first_same, first_n, m),
                "first approach same or variant": share(first_sv, first_n, m)}
        out["judged"]["pairs"] = {"guided": int(sum(r["kind"] == "guided" for r in judged)),
                                  "plain": int(sum(r["kind"] == "plain" for r in judged)),
                                  "unparsed": int(sum(not r["parsed"] for r in judged)),
                                  "not both deriving": int(sum(r["parsed"] and not ok(r) for r in judged))}
    return out


def run(config: Path, out: Path | None, boot_draws: int) -> None:
    cfg = approaches.load_config(config)
    mcfg = method.load_config(cfg["method"])
    base = method.out_dir(mcfg, None)
    items = approaches.draw(method.read_items(base), cfg["items"], cfg["seed"])
    figures = {}
    for label in mcfg["models"]:
        stages = {s: _stage(base, s, label) for s in approaches.STAGES}
        if all(v is None for v in stages.values()):
            continue
        figures[label] = model_figures(items, method.read_stage(base, "attempts", label), stages["propose"],
                                       stages["solve"], stages["judge"], boot_draws)
        figures[label]["stages complete"] = [s for s, v in stages.items() if v is not None]
    out = out or base / "approaches" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.json").write_text(json.dumps(figures, indent=1))
    lines = [f"Approach census {base}: {len(items)} items drawn by domain {cfg['items']}. Intervals: 95% item "
             "bootstrap. Judged shares count only pairs where both solutions derive their answers.", ""]
    for label, res in figures.items():
        lines.append(f"{label} (stages complete: {', '.join(res['stages complete'])})")
        for section, block in res.items():
            if section == "stages complete":
                continue
            lines.append(f"  {section}")
            for k, v in block.items():
                if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
                    lines.append(f"    {k:<14} " + "; ".join(f"{a} {_fmt(b)}" for a, b in v.items()))
                elif isinstance(v, dict) and "value" in v:
                    lines.append(f"    {k:<14} {_fmt(v)}")
                else:
                    lines.append(f"    {k}: {v}")
        lines.append("")
    text = "\n".join(lines)
    (out / "report.txt").write_text(text)
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args(argv)
    run(args.config, args.out, args.boot)


if __name__ == "__main__":
    main()
