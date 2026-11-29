"""Analysis of the open-task census (docs/dev/OPEN_TASKS_SPEC.md, "What to report"; docs/dev/OPEN_TASKS_NOTES.md).

  python -m evotaste.analysis.open_tasks configs/open-tasks.yaml [--families F,G] [--out DIR] [--boot 1000]
      [--labels FILE ...]

Reads a finished census (problems, the attempts of every model that has them, and, once they exist, the pairs and the
judge's verdicts; a stage whose manifest is not the config's stops the command) and writes report.txt, figures.json and
strategies.json to DIR, by default <census>/analysis. With --labels, reader label files (JSON lines `reader_id`,
`relation`, optionally `reader`) are compared with the judge through reader-key.jsonl.

Per model, per family and overall:
  1. validity: the share of attempts whose program ran and returned valid, reproducible answers on every instance, the
     share of each other outcome (cut off, no program, crash, late, invalid, nondeterministic), answer length
  2. level and spread: the mean score (an attempt that is not valid scores 0 on its failed instances), the mean over
     problems of the within-problem standard deviation of the score across the model's attempts, the best of the
     attempts against their mean, and the share of problems on which the best attempt beats the median by more than 0.1
  3. method variation: among spontaneous pairs of valid attempts, the share judged different, and variant or different;
     the mechanical construct distance (open_tasks.constructs) of the same pairs, by verdict
  4. whether method matters: the mean absolute score gap of pairs judged different against pairs judged same, and the
     share of problems on which the best attempt uses a different method from the modal one (the judge's verdict on the
     best-modal pair; a best attempt that is itself the modal one counts as the same method)
  5. across models: on cross pairs, the share judged different, and which model's attempt scores higher
  6. strategies: from the judge's approach descriptions (one per judged attempt), per family, counts by a keyword
     grouping and the most frequent descriptions, verbatim

Intervals are 95% percentile intervals of a bootstrap over problems, resampled within families (the same draws for
every figure); shares of pairs are ratios of problem sums, so a problem's pairs move together.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats as sps

from evotaste import method
from evotaste.analysis.method import Boot, fig, kappa
from evotaste.open_tasks import census, constructs
from evotaste.open_tasks.harness import OUTCOMES
from evotaste.records import read_jsonl_gz

SEED = 20261129
ORDINAL = {r: k for k, r in enumerate(method.RELATIONS)}
# Keyword groups of the judge's approach descriptions (a description may fall into several)
GROUPS = {
    "greedy or constructive rule": r"greedy|first[- ]fit|best[- ]fit|decreasing|sort|nearest|cheapest|largest|smallest|"
                                   r"efficien|ratio|longest|lpt|shortest[- ]path|spanning tree|kruskal|prim|dijkstra",
    "local search or exchange": r"local search|swap|2-opt|exchange|interchange|move|hill|improv|refine|relocat|flip",
    "simulated annealing": r"anneal",
    "tabu search": r"tabu",
    "evolutionary or population": r"genetic|evolution|population|crossover|mutation|cma|differential|swarm|pso",
    "restarts or iterated search": r"restart|multi-?start|iterated|perturb|kick",
    "exact or solver": r"linear program|\blp\b|integer program|\bilp\b|milp|linprog|branch|exhaustive|brute|"
                       r"dynamic programming|\bdp\b|exact|enumerat|backtrack",
    "random sampling": r"random (?:search|sampl|assign|choice|point)|monte carlo",
    "direct search": r"nelder|simplex|pattern search|coordinate|compass|powell",
    "gradient": r"gradient|bfgs|newton|quasi",
}


# ---------------------------------------------------------------------------------------------------------------
# Loading


def load(cfg: dict) -> dict:
    """The census's records: problems, attempts per model (the models whose attempts stage exists), pairs and judged
    pairs (None while those stages are missing), each checked against the config's manifests (census.accepted)."""
    base = census.out_dir(cfg)
    problems = census.read_problems(cfg, report=True)
    attempts = {}
    for label in cfg["models"]:
        if method.manifest_path(base, "attempts", label).exists():
            attempts[label] = census.read_attempts(cfg, label, report=True)
    judged = None
    if method.manifest_path(base, "judge", None).exists():
        method.stored_manifest(base, "pairs", expected=census.report_manifest(cfg, "pairs"))
        judged = method.read_stage(base, "judge", None, census.report_manifest(cfg, "judge"))
    return {"problems": problems, "attempts": attempts, "judged": judged}


# ---------------------------------------------------------------------------------------------------------------
# Figures


class Index:
    """Problems in order, their families, and per-problem sums over records."""

    def __init__(self, problems: list[dict]):
        self.ids = [p["id"] for p in problems]
        self.row = {pid: k for k, pid in enumerate(self.ids)}
        self.family = np.array([p["family"] for p in problems])

    def sums(self, records, value=lambda r: 1.0) -> np.ndarray:
        out = np.zeros(len(self.ids))
        for r in records:
            out[self.row[r["uid"] if "uid" in r else r["problem"]]] += value(r)
        return out

    def scopes(self):
        yield "all", np.ones(len(self.ids), bool)
        for f in sorted(set(self.family)):
            yield f, self.family == f


def _ratio(boot: Boot, num, den, mask) -> dict:
    return fig(boot.ratio(np.where(mask, num, 0), np.where(mask, den, 0)), int(np.sum(np.where(mask, den, 0))))


def _per_problem(idx: Index, records: list[dict]) -> dict[str, np.ndarray]:
    """Per problem: attempts, valid ones, outcome counts, tokens, and the score statistics over the attempts."""
    by = collections.defaultdict(list)
    for r in records:
        by[r["problem"]].append(r)
    n = len(idx.ids)
    out = {k: np.zeros(n) for k in ("attempts", "tokens", "score", "sd", "best", "mean", "beats_median",
                                    "valid_score", *OUTCOMES)}
    out["has"] = np.zeros(n)
    for pid, rs in by.items():
        k = idx.row[pid]
        s = np.array([r["score"] for r in rs])
        out["attempts"][k], out["score"][k] = len(rs), s.sum()
        out["tokens"][k] = sum(r["completion_tokens"] for r in rs)
        for r in rs:
            out[r["status"]][k] += 1
        out["valid_score"][k] = sum(r["score"] for r in rs if r["valid"])
        out["sd"][k], out["best"][k], out["mean"][k] = s.std(ddof=1) if len(s) > 1 else 0.0, s.max(), s.mean()
        out["beats_median"][k] = float(s.max() - np.median(s) > 0.1)
        out["has"][k] = 1.0
    return out


def attempt_figures(idx: Index, boot: Boot, records: list[dict]) -> dict:
    pp = _per_problem(idx, records)
    out = {}
    for scope, mask in idx.scopes():
        f = {"attempts": int(pp["attempts"][mask].sum())}
        for o in OUTCOMES:
            f[o] = _ratio(boot, pp[o], pp["attempts"], mask)
        f["tokens"] = _ratio(boot, pp["tokens"], pp["attempts"], mask)
        f["mean_score"] = _ratio(boot, pp["score"], pp["attempts"], mask)
        f["mean_score_of_valid"] = _ratio(boot, pp["valid_score"], pp["ok"], mask)
        for k in ("sd", "best", "mean", "beats_median"):
            f[{"sd": "within_problem_sd", "best": "best_of_attempts", "mean": "mean_of_attempts",
               "beats_median": "best_beats_median_by_0.1"}[k]] = _ratio(boot, pp[k], pp["has"], mask)
        out[scope] = f
    return out


def _scores(attempts: dict) -> dict:
    return {(r["model"], r["problem"], r["sample"]): r for rs in attempts.values() for r in rs}


def _side(r: dict, side: str) -> tuple:
    return r[side]["model"], r["uid"], r[side]["sample"]


def pair_figures(idx: Index, boot: Boot, judged: list[dict], attempts: dict, kind: str, label: str | None) -> dict:
    """Shares judged different and variant or different, construct distances by verdict, and score gaps by verdict,
    over the parsed pairs of one kind (of one model, or a cross pair's models)."""
    by = _scores(attempts)
    rows = [r for r in judged if r["kind"] == kind and r["parsed"] and (label is None or r["a"]["model"] == label)]
    gap, dist = {}, {}
    for r in rows:
        a, b = by[_side(r, "a")], by[_side(r, "b")]
        gap[r["id"]] = abs(a["score"] - b["score"])
        dist[r["id"]] = constructs.distance(constructs.profile(a["program"]), constructs.profile(b["program"]))
    n = idx.sums(rows)
    out = {}
    for scope, mask in idx.scopes():
        f = {"pairs": int(n[mask].sum()),
             "different": _ratio(boot, idx.sums(rows, lambda r: r["relation"] == "different"), n, mask),
             "variant_or_different": _ratio(boot, idx.sums(rows, lambda r: r["relation"] != "same"), n, mask)}
        for rel in method.RELATIONS:
            sel = [r for r in rows if r["relation"] == rel]
            m = idx.sums(sel)
            f[f"distance_{rel}"] = _ratio(boot, idx.sums(sel, lambda r: dist[r["id"]]), m, mask)
            f[f"score_gap_{rel}"] = _ratio(boot, idx.sums(sel, lambda r: gap[r["id"]]), m, mask)
        diff = [r for r in rows if r["relation"] == "different"]
        same = [r for r in rows if r["relation"] == "same"]
        d, s = idx.sums(diff), idx.sums(same)
        draws = (boot.ratio(np.where(mask, idx.sums(diff, lambda r: gap[r["id"]]), 0), np.where(mask, d, 0))
                 - boot.ratio(np.where(mask, idx.sums(same, lambda r: gap[r["id"]]), 0), np.where(mask, s, 0)))
        f["score_gap_different_minus_same"] = fig(draws)
        sel = [r for r in rows if mask[idx.row[r["uid"]]]]
        rho = (sps.spearmanr([dist[r["id"]] for r in sel], [ORDINAL[r["relation"]] for r in sel])[0]
               if len({r["relation"] for r in sel}) > 1 and len({dist[r["id"]] for r in sel}) > 1 else np.nan)
        f["distance_spearman"] = round(float(rho), 4) if np.isfinite(rho) else None
        out[scope] = f
    return out


def best_modal_figures(idx: Index, boot: Boot, judged: list[dict], records: list[dict], label: str) -> dict:
    """The share of problems (with two or more valid attempts) on which the best attempt uses a different method from
    the modal one, and variant or different."""
    verdict = {r["uid"]: r["relation"] for r in judged if r["kind"] == "best-modal" and r["parsed"]
               and r["a"]["model"] == label}
    by = collections.defaultdict(list)
    for r in records:
        by[r["problem"]].append(r)
    has, diff, vd = (np.zeros(len(idx.ids)) for _ in range(3))
    for pid, rs in by.items():
        bm = census.best_and_modal(rs)
        if bm is None or (bm[0] != bm[1] and pid not in verdict):  # unparsed: left out
            continue
        k = idx.row[pid]
        has[k] = 1
        rel = "same" if bm[0] == bm[1] else verdict[pid]
        diff[k], vd[k] = rel == "different", rel != "same"
    return {scope: {"problems": int(has[mask].sum()), "best_not_modal_method": _ratio(boot, diff, has, mask),
                    "best_not_modal_variant_or_different": _ratio(boot, vd, has, mask)}
            for scope, mask in idx.scopes()}


def cross_figures(idx: Index, boot: Boot, judged: list[dict], attempts: dict, models: tuple[str, str]) -> dict:
    """On the cross pairs of two models: the shares judged different, and the mean score of each model's attempt and
    the share of pairs in which the second model's scores higher."""
    by = _scores(attempts)
    rows = [r for r in judged if r["kind"] == "cross" and r["parsed"]
            and {r["a"]["model"], r["b"]["model"]} == set(models)]
    score = {r["id"]: {by[_side(r, x)]["model"]: by[_side(r, x)]["score"] for x in ("a", "b")} for r in rows}
    first = {pid: s[models[0]] for pid, s in score.items()}
    second = {pid: s[models[1]] for pid, s in score.items()}
    n = idx.sums(rows)
    out = {}
    for scope, mask in idx.scopes():
        out[scope] = {"pairs": int(n[mask].sum()),
                      "different": _ratio(boot, idx.sums(rows, lambda r: r["relation"] == "different"), n, mask),
                      "variant_or_different": _ratio(boot, idx.sums(rows, lambda r: r["relation"] != "same"), n,
                                                     mask),
                      f"score_{models[0]}": _ratio(boot, idx.sums(rows, lambda r: first[r["id"]]), n, mask),
                      f"score_{models[1]}": _ratio(boot, idx.sums(rows, lambda r: second[r["id"]]), n, mask),
                      f"{models[1]}_higher": _ratio(boot, idx.sums(rows, lambda r: second[r["id"]] > first[r["id"]]),
                                                    n, mask),
                      f"{models[0]}_higher": _ratio(boot, idx.sums(rows, lambda r: first[r["id"]] > second[r["id"]]),
                                                    n, mask)}
    return out


def judge_figures(judged: list[dict]) -> dict:
    """Parsed replies per kind, and the agreement of swapped repeats with their pairs."""
    by_id = {r["id"]: r for r in judged}
    rep = [(r, by_id[r["of"]]) for r in judged if r["kind"] == "repeat" and r["parsed"] and by_id[r["of"]]["parsed"]]
    a, b = [x["relation"] for x, _ in rep], [y["relation"] for _, y in rep]
    return {"pairs": dict(collections.Counter(r["kind"] for r in judged)),
            "unparsed": sum(not r["parsed"] for r in judged),
            "repeats": {"pairs": len(rep),
                        "agree": round(float(np.mean(np.array(a) == np.array(b))), 4) if rep else None,
                        "kappa": round(kappa(a, b), 4) if rep else None}}


def strategies(judged: list[dict], top: int = 15) -> dict:
    """Per family: one approach description per judged attempt (its first pair, repeats left out), counted by keyword
    group, and the most frequent descriptions."""
    seen, by_family = set(), collections.defaultdict(list)
    for r in sorted(judged, key=lambda r: r["id"]):
        if r["kind"] == "repeat" or not r["parsed"]:
            continue
        for side in ("a", "b"):
            key = _side(r, side)
            if key not in seen:
                seen.add(key)
                by_family[r["domain"]].append(r[f"approach_{side}"].strip())
    out = {}
    for fam, texts in sorted(by_family.items()):
        groups = {g: sum(bool(re.search(p, t, re.I)) for t in texts) for g, p in GROUPS.items()}
        unmatched = sum(not any(re.search(p, t, re.I) for p in GROUPS.values()) for t in texts)
        common = collections.Counter(re.sub(r"\s+", " ", t.lower().rstrip(".")) for t in texts).most_common(top)
        out[fam] = {"attempts": len(texts), "groups": groups, "unmatched": unmatched,
                    "most_common": [[t, c] for t, c in common]}
    return out


def readers(base: Path, files: list[Path]) -> dict:
    """The readers' labels against the judge's verdicts on the reader sample."""
    key = {k["reader_id"]: k for k in map(json.loads, (base / "reader-key.jsonl").read_text().splitlines())}
    labels = [json.loads(line) for f in files for line in Path(f).read_text().splitlines() if line.strip()]
    pairs = [(key[x["reader_id"]]["relation"], x["relation"]) for x in labels]
    table = collections.Counter(pairs)
    return {"labels": len(pairs),
            "agree": round(float(np.mean([a == b for a, b in pairs])), 4) if pairs else None,
            "kappa": round(kappa(*zip(*pairs)), 4) if pairs else None,
            "judge_by_reader": {j: {r: table[(j, r)] for r in method.RELATIONS} for j in method.RELATIONS}}


def figures(cfg: dict, data: dict, b: int, labels: list[Path] = ()) -> dict:
    idx = Index(data["problems"])
    boot = Boot(idx.family, b, SEED)
    out = {"problems": len(idx.ids), "families": sorted(set(idx.family)),
           "attempts": {lbl: attempt_figures(idx, boot, rs) for lbl, rs in data["attempts"].items()}}
    judged = data["judged"]
    if judged is not None:
        subjects = cfg["pairs"]["subjects"]
        out["variation"] = {lbl: pair_figures(idx, boot, judged, data["attempts"], "spontaneous", lbl)
                            for lbl in subjects}
        out["best_modal"] = {lbl: best_modal_figures(idx, boot, judged, data["attempts"][lbl], lbl)
                             for lbl in subjects}
        out["cross"] = {"+".join(c): cross_figures(idx, boot, judged, data["attempts"], tuple(c))
                        for c in cfg["pairs"]["cross"]}
        out["judge"] = judge_figures(judged)
        out["strategies"] = strategies(judged)
        if labels:
            out["readers"] = readers(census.out_dir(cfg), labels)
    return out


# ---------------------------------------------------------------------------------------------------------------
# The report


def _f(x: dict | None, pct: bool = False) -> str:
    if not x or x.get("value") is None:
        return "-"
    k = 100 if pct else 1
    lo, hi = x["ci"]
    ci = "" if lo is None else f" ({lo * k:.{1 if pct else 3}f} to {hi * k:.{1 if pct else 3}f})"
    return f"{x['value'] * k:.{1 if pct else 3}f}{'%' if pct else ''}{ci}"


def report(fg: dict) -> str:
    lines = [f"Open-task census: {fg['problems']} problems of {len(fg['families'])} families "
             f"({', '.join(fg['families'])}). Intervals: problem bootstrap within families.", ""]
    scopes = ["all", *fg["families"]]
    for lbl, by in fg["attempts"].items():
        lines += [f"== {lbl}: validity, level and spread"]
        for s in scopes:
            f = by[s]
            lines.append(f"  {s:13s} attempts {f['attempts']}: valid {_f(f['ok'], True)}; cut off "
                         f"{_f(f['cut off'], True)}; "
                         f"no program {_f(f['no program'], True)}; crash {_f(f['crash'], True)}; late "
                         f"{_f(f['late'], True)}; invalid {_f(f['invalid'], True)}; nondeterministic "
                         f"{_f(f['nondeterministic'], True)}; tokens {_f(f['tokens'])}")
            lines.append(f"  {'':13s} mean score {_f(f['mean_score'])}, of valid {_f(f['mean_score_of_valid'])}; "
                         f"within-problem SD {_f(f['within_problem_sd'])}; best {_f(f['best_of_attempts'])} against "
                         f"mean {_f(f['mean_of_attempts'])}; best beats median by >0.1 on "
                         f"{_f(f['best_beats_median_by_0.1'], True)} of problems")
        lines.append("")
    for lbl, by in fg.get("variation", {}).items():
        lines += [f"== {lbl}: method variation (spontaneous pairs of valid attempts) and whether method matters"]
        for s in scopes:
            f, bm = by[s], fg["best_modal"][lbl][s]
            lines.append(f"  {s:13s} pairs {f['pairs']}: different {_f(f['different'], True)}, variant or different "
                         f"{_f(f['variant_or_different'], True)}; construct distance same {_f(f['distance_same'])}, "
                         f"variant {_f(f['distance_variant'])}, different {_f(f['distance_different'])}")
            lines.append(f"  {'':13s} score gap same {_f(f['score_gap_same'])}, variant {_f(f['score_gap_variant'])}, "
                         f"different {_f(f['score_gap_different'])} (different - same "
                         f"{_f(f['score_gap_different_minus_same'])}); best attempt not of the modal method on "
                         f"{_f(bm['best_not_modal_method'], True)} of {bm['problems']} problems (variant or different "
                         f"{_f(bm['best_not_modal_variant_or_different'], True)})")
        lines.append("")
    for name, by in fg.get("cross", {}).items():
        a, b = name.split("+")
        lines += [f"== across models {a} and {b} (one valid attempt of each per problem)"]
        for s in scopes:
            f = by[s]
            lines.append(f"  {s:13s} pairs {f['pairs']}: different {_f(f['different'], True)}, variant or different "
                         f"{_f(f['variant_or_different'], True)}; score {a} {_f(f['score_' + a])}, {b} "
                         f"{_f(f['score_' + b])}; {b} higher in {_f(f[b + '_higher'], True)}, {a} higher in "
                         f"{_f(f[a + '_higher'], True)}")
        lines.append("")
    if "judge" in fg:
        j = fg["judge"]
        lines += [f"== judge: pairs {j['pairs']}, unparsed {j['unparsed']}; swapped repeats agree "
                  f"{j['repeats']['agree']} (kappa {j['repeats']['kappa']}, {j['repeats']['pairs']} pairs)", ""]
        lines += ["== strategies seen (judge's approach descriptions, one per judged attempt)"]
        for fam, s in fg["strategies"].items():
            groups = ", ".join(f"{g} {c}" for g, c in sorted(s["groups"].items(), key=lambda x: -x[1]) if c)
            lines.append(f"  {fam} ({s['attempts']} attempts; unmatched {s['unmatched']}): {groups}")
            for t, c in s["most_common"][:8]:
                lines.append(f"    {c:3d}  {t}")
        lines.append("")
    if "readers" in fg:
        r = fg["readers"]
        lines += [f"== readers: {r['labels']} labels, agreement with the judge {r['agree']} (kappa {r['kappa']})"]
        for jv, row in r["judge_by_reader"].items():
            lines.append(f"  judge {jv:9s} readers: " + ", ".join(f"{k} {v}" for k, v in row.items()))
    return "\n".join(lines) + "\n"


def run(config: Path, families: str | None, out: Path | None, b: int, labels: list[Path]) -> None:
    cfg = census.load_config(config, families)
    fg = figures(cfg, load(cfg), b, labels)
    out = out or census.out_dir(cfg) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.json").write_text(json.dumps(fg, indent=1))
    if "strategies" in fg:
        (out / "strategies.json").write_text(json.dumps(fg["strategies"], indent=1))
    text = report(fg)
    (out / "report.txt").write_text(text)
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--families")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--labels", type=Path, nargs="*", default=[])
    args = ap.parse_args(argv)
    run(args.config, args.families, args.out, args.boot, args.labels)


if __name__ == "__main__":
    main()
