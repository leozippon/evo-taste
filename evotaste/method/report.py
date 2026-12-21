"""Method comparison of a run's members: the report (stages in evotaste/method/comparison.py).

  python -m evotaste.method.report configs/comparison/<name>.yaml [--labels FILE ...] [--boot 1000] [--out DIR]

Per role (training, selection) and overall, with intervals from a bootstrap over problems within families; "member
minus base" pairs the member with the base model problem by problem. Writes report.txt and figures.json to DIR (by
default <out>/report). The judge's and the instrument's sections appear once their stages are complete.

  1. Level: mean score, valid share, mean score of valid attempts and best of the episodes (the mean over problems of
     the best score), per member and for the base model, and member minus base.
  2. Method, by the judge: among judged pairs of each kind and step, the share judged different and the share judged
     variant or different, and each against the floor (base against base) on the problems both have; with reader
     label files (JSON lines `reader_id`, `relation`), the readers' labels against the judge's verdicts.
  3. The improvement habit, by the phase instrument: among valid attempts the share with an improvement phase, among
     those the share whose phase works, and the score within problem (an attempt's score less the mean of the label's
     valid attempts at the problem) of construction-only, inert-phase and working-phase attempts; member minus base.
  4. Lineage signature: for each feature of an attempt (mechanical: has a phase, has a working phase, each kind; judge:
     each keyword group of its approach description), the share of variance between problems (eta squared), and the
     intraclass correlation of lineages on values centred by problem (the share of what is left that lies between
     lineages, with its p against lineage labels shuffled among each problem's attempts), per step and role; and per
     step and feature the rank correlation, across lineages, of a lineage's profile (its mean of the centred values) on
     training families with its profile on selection families (one-sided permutation p).
  5. Libraries and introspection: the share of attempts whose program imports a module outside the statement's
     libraries (a crash under the import limit), per label, and the mean over members per step; and per label the
     attempts whose program shows a sign of introspection (harness.introspection), with the label's mean score
     without them.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

from evotaste import stages
from evotaste.method import comparison as cmp
from evotaste.method.judge import RELATIONS
from evotaste.method.phases import features as mechanical_features
from evotaste.method.stats import SEED, Boot, between_lineages, fig, kappa, rank_correlation

SCOPES = ("all", "training", "selection")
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


def load(cfg: dict) -> dict:
    """The evaluations' records per label (the base model first, then the members by step), and the judged pairs and
    the phase readings of the stages that exist, each checked against the settings the config gives it now."""
    out = Path(cfg["out"])
    records, shas = cmp.read_evaluations(cfg)
    members = cmp.members(cfg)
    labels = [cfg["base"], *sorted(members, key=lambda m: (members[m]["step"], m))]
    data = {"labels": labels, "records": {label: records[label] for label in labels}, "judged": None, "phases": {}}
    if (out / "judge" / "manifest.json").exists():
        data["judged"] = stages.read_stage(out / "judge", cmp.settings(cfg, "judge", shas))
    for label in labels:
        if (out / "phases" / label / "manifest.json").exists():
            data["phases"][label] = stages.read_stage(out / "phases" / label, cmp.settings(cfg, "phases", shas, label))
    return data


class Index:
    """The problems in order, their families and roles, and per-problem sums over records."""

    def __init__(self, records: dict[str, list[dict]], b: int):
        role = {r["problem"]: (r["family"], r["role"]) for rs in records.values() for r in rs}
        self.ids = sorted(role)
        self.row = {u: k for k, u in enumerate(self.ids)}
        self.family = np.array([role[u][0] for u in self.ids])
        self.role = np.array([role[u][1] for u in self.ids])
        self.boot = Boot(self.family, b, SEED)

    def sums(self, records, value=lambda r: 1.0) -> np.ndarray:
        out = np.zeros(len(self.ids))
        for r in records:
            out[self.row[r["problem"]]] += value(r)
        return out

    def mask(self, scope: str) -> np.ndarray:
        return np.ones(len(self.ids), bool) if scope == "all" else self.role == scope

    def ratio(self, num, den, scope: str) -> np.ndarray:
        m = self.mask(scope)
        return self.boot.ratio(np.where(m, num, 0), np.where(m, den, 0))


def _fig(draws, n=None) -> dict:
    return fig(draws, None if n is None else int(n))


# ---------------------------------------------------------------------------------------------------------------
# 1. Level


def level(idx: Index, records: dict, base: str) -> dict:
    def arrays(rs):
        best = np.zeros(len(idx.ids))
        for r in rs:
            best[idx.row[r["problem"]]] = max(best[idx.row[r["problem"]]], r["reward"])
        has = idx.sums(rs) > 0
        return {"n": idx.sums(rs), "score": idx.sums(rs, lambda r: r["reward"]),
                "valid": idx.sums(rs, lambda r: float(r["valid"])),
                "valid_score": idx.sums(rs, lambda r: r["reward"] * r["valid"]), "best": best,
                "problems": has.astype(float)}

    def draws(a, scope):
        return {"score": idx.ratio(a["score"], a["n"], scope), "valid": idx.ratio(a["valid"], a["n"], scope),
                "valid_score": idx.ratio(a["valid_score"], a["valid"], scope),
                "best": idx.ratio(a["best"], a["problems"], scope)}

    arr = {label: arrays(rs) for label, rs in records.items()}
    out = {}
    for label, a in arr.items():
        out[label] = {}
        for scope in SCOPES:
            d, n = draws(a, scope), int(a["n"][idx.mask(scope)].sum())
            f = {k: _fig(v, n) for k, v in d.items()}
            if label != base:
                db = draws(arr[base], scope)
                f["minus_base"] = {k: _fig(d[k] - db[k]) for k in d}
            out[label][scope] = f
    return out


# ---------------------------------------------------------------------------------------------------------------
# 2. Method, by the judge


def method_figures(idx: Index, judged: list[dict]) -> dict:
    parsed = [r for r in judged if r["parsed"]]
    floor = [r for r in parsed if r["kind"] == "base-base"]
    nf = idx.sums(floor)

    def shares(rs, scope, mask=None):
        keep = np.ones(len(idx.ids), bool) if mask is None else mask
        n = np.where(keep, idx.sums(rs), 0)
        d = np.where(keep, idx.sums(rs, lambda r: float(r["relation"] == "different")), 0)
        v = np.where(keep, idx.sums(rs, lambda r: float(r["relation"] != "same")), 0)
        return n, idx.ratio(d, n, scope), idx.ratio(v, n, scope)

    def block(rs):
        out = {}
        for scope in SCOPES:
            n, d, v = shares(rs, scope)
            shared = (n > 0) & (nf > 0)
            ns, ds, vs = shares(rs, scope, shared)
            nfs, fd, fv = shares(floor, scope, shared)
            out[scope] = {"pairs": int(n[idx.mask(scope)].sum()), "different": _fig(d), "variant_or_different": _fig(v),
                          "shared_pairs": int(ns[idx.mask(scope)].sum()),
                          "floor_pairs": int(nfs[idx.mask(scope)].sum()),
                          "minus_floor": {"different": _fig(ds - fd), "variant_or_different": _fig(vs - fv)}}
        return out

    out = {"base-base": block(floor), "parsed": len(parsed), "judged": len(judged)}
    for kind in ("member-base", "member-member", "lineage"):
        rs = [r for r in parsed if r["kind"] == kind]
        for step in sorted({r["step"] for r in rs}):
            at = [r for r in rs if r["step"] == step]
            out[f"{kind}@{step}"] = block(at)
            if kind != "lineage":
                out[f"{kind}@{step}"]["units"] = {u: block([r for r in at if r["unit"] == u])["all"]
                                                  for u in sorted({r["unit"] for r in at})}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 3. The improvement habit


def habit(idx: Index, phases: dict, base: str) -> dict:
    def draws(rs, scope):
        """Bootstrap draws of the label's figures in the scope, and its counts there."""
        mean = collections.defaultdict(list)
        for r in rs:
            mean[r["problem"]].append(r["reward"])
        mean = {u: float(np.mean(v)) for u, v in mean.items()}
        known = [r for r in rs if r["phase"] is not None]
        with_phase = [r for r in known if r["phase"]]
        groups = {"construction": [r for r in known if not r["phase"]],
                  "inert": [r for r in with_phase if r["effect"] == "inert"],
                  "working": [r for r in with_phase if r["effect"] == "working"]}
        d = {"with_phase": idx.ratio(idx.sums(with_phase), idx.sums(known), scope),
             "working": idx.ratio(idx.sums(groups["working"]), idx.sums(with_phase), scope),
             "unknown": idx.ratio(idx.sums(rs, lambda r: float(r["effect"] == "unknown" or r["phase"] is None)),
                                  idx.sums(rs), scope)}
        for g, grs in groups.items():
            d[f"within_{g}"] = idx.ratio(idx.sums(grs, lambda r: r["reward"] - mean[r["problem"]]), idx.sums(grs),
                                         scope)
        def n(xs):
            return sum(scope == "all" or r["role"] == scope for r in xs)

        counts = {"valid": n(rs), "with_phase": n(with_phase), **{g: n(v) for g, v in groups.items()}}
        return d, counts

    out = {}
    for label, rs in phases.items():
        out[label] = {}
        for scope in SCOPES:
            d, counts = draws(rs, scope)
            f = {k: _fig(v) for k, v in d.items()} | {"counts": counts}
            if label != base and base in phases:
                db, _ = draws(phases[base], scope)
                f["minus_base"] = {k: _fig(d[k] - db[k]) for k in ("with_phase", "working")}
            out[label][scope] = f
    return out


# ---------------------------------------------------------------------------------------------------------------
# 4. Lineage signature


def features(phases: dict, judged: list[dict] | None, members: dict) -> dict:
    """Per member, (uid, episode) -> feature -> 0 or 1: mechanical features of every valid attempt whose reading is
    known, and keyword groups of the first approach description the judge gave of an attempt."""
    out = collections.defaultdict(dict)
    for label in members:
        for r in phases.get(label, []):
            if (f := mechanical_features(r)) is not None:
                out[label][(r["problem"], r["episode"])] = f
    described = {}
    for r in sorted(judged or [], key=lambda r: r["id"]):
        if r["parsed"]:
            for side in ("a", "b"):
                key = (r[side]["label"], r["problem"], r[side]["episode"])
                described.setdefault(key, (r["role"], r[f"approach_{side}"]))
    for (label, uid, sample), (_, text) in described.items():
        if label in members:
            f = out[label].setdefault((uid, sample), {})
            f |= {f"judge: {g}": int(bool(re.search(p, text, re.I))) for g, p in GROUPS.items()}
    return out


def signature(idx: Index, feats: dict, members: dict) -> dict:
    out = {}
    for step in sorted({m["step"] for m in members.values()}):
        labels = sorted(lbl for lbl, m in members.items() if m["step"] == step)
        names = sorted({k for lbl in labels for f in feats.get(lbl, {}).values() for k in f})
        out[step] = {}
        for name in names:
            rows = [(labels.index(lbl), idx.row[u], f[name]) for lbl in labels
                    for (u, _), f in feats.get(lbl, {}).items() if name in f]
            g, p, y = (np.array(c) for c in zip(*rows))
            entry, profile = {}, {}
            for scope in ("training", "selection"):
                keep = idx.role[p] == scope
                share = between_lineages(g[keep], p[keep], y[keep])
                if share is None:
                    continue
                entry[scope] = share
                pk = np.unique(p[keep], return_inverse=True)[1]
                centred = y[keep] - (np.bincount(pk, y[keep]) / np.bincount(pk))[pk]
                profile[scope] = [float(centred[g[keep] == k].mean()) if (g[keep] == k).any() else np.nan
                                  for k in range(len(labels))]
            if len(profile) == 2:
                x, z = np.array(profile["training"]), np.array(profile["selection"])
                ok = ~(np.isnan(x) | np.isnan(z))
                rho, pv = rank_correlation(x[ok], z[ok]) if ok.sum() >= 3 else (float("nan"), float("nan"))
                entry["training_predicts_selection"] = {"lineages": int(ok.sum()), "spearman": round(rho, 4),
                                                        "permutation_p": round(pv, 4)}
            if entry:
                out[step][name] = entry
    return out


# ---------------------------------------------------------------------------------------------------------------
# 5. Libraries


def libraries(idx: Index, records: dict, members: dict) -> dict:
    out = {"labels": {}}
    for label, rs in records.items():
        progs = [r for r in rs if r["program"]]
        flags = {(r["problem"], r["episode"]): bool(cmp.foreign_imports(r["program"])) for r in progs}
        out["labels"][label] = {
            scope: {"programs": int(idx.sums(progs)[idx.mask(scope)].sum()),
                    "share": _fig(idx.ratio(idx.sums(progs, lambda r: float(flags[(r["problem"], r["episode"])])),
                                            idx.sums(progs), scope))} for scope in SCOPES}
        out["labels"][label]["modules"] = dict(collections.Counter(
            x for r in progs for x in cmp.foreign_imports(r["program"])).most_common(8))
        clean = [r for r in rs if not r["introspection"]]
        out["labels"][label]["introspection"] = {
            "attempts": len(rs) - len(clean),
            "kinds": dict(collections.Counter(k for r in rs for k in r["introspection"]).most_common()),
            "score": {scope: _fig(idx.ratio(idx.sums(rs, lambda r: r["reward"]), idx.sums(rs), scope))
                      for scope in SCOPES},
            "score_without": {scope: _fig(idx.ratio(idx.sums(clean, lambda r: r["reward"]), idx.sums(clean), scope))
                              for scope in SCOPES}}
    for step in sorted({m["step"] for m in members.values()}):
        at = [lbl for lbl, m in members.items() if m["step"] == step]
        out[f"members@{step}"] = round(float(np.mean([out["labels"][lbl]["all"]["share"]["value"] for lbl in at])), 4)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Report


def readers(out: Path, files: list[Path]) -> dict:
    """The readers' labels against the judge's verdicts on the reader sample."""
    key = {k["reader_id"]: k for k in map(json.loads, (out / "reader-key.jsonl").read_text().splitlines())}
    labels = [json.loads(line) for f in files for line in Path(f).read_text().splitlines() if line.strip()]
    pairs = [(key[x["reader_id"]]["relation"], x["relation"]) for x in labels]
    table = collections.Counter(pairs)
    return {"labels": len(pairs),
            "agree": round(float(np.mean([a == b for a, b in pairs])), 4) if pairs else None,
            "kappa": round(kappa(*zip(*pairs)), 4) if pairs else None,
            "judge_by_reader": {j: {r: table[(j, r)] for r in RELATIONS} for j in RELATIONS}}


def figures(cfg: dict, data: dict, b: int, labels: list[Path] = ()) -> dict:
    idx = Index(data["records"], b)
    members = cmp.members(cfg)
    out = {"problems": len(idx.ids), "level": level(idx, data["records"], cfg["base"]),
           "libraries": libraries(idx, data["records"], members)}
    if data["judged"] is not None:
        out["method"] = method_figures(idx, data["judged"])
        if labels:
            out["readers"] = readers(Path(cfg["out"]), labels)
    if data["phases"]:
        out["habit"] = habit(idx, data["phases"], cfg["base"])
    if data["phases"] or data["judged"] is not None:
        out["signature"] = signature(idx, features(data["phases"], data["judged"], members), members)
    return out


def _f(x: dict | None, pct: bool = False) -> str:
    if not x or x.get("value") is None:
        return "-"
    k, d = (100, 1) if pct else (1, 3)
    lo, hi = x["ci"]
    ci = "" if lo is None else f" ({lo * k:.{d}f} to {hi * k:.{d}f})"
    return f"{x['value'] * k:.{d}f}{'%' if pct else ''}{ci}"


def report(fg: dict, labels: list[str]) -> str:
    lines = [f"Method comparison of members on {fg['problems']} fixed problems; intervals: problem bootstrap within "
             "families; member minus base paired by problem.", "", "== 1. Level"]
    for label in labels:
        for scope in SCOPES:
            f = fg["level"][label][scope]
            line = (f"  {label:9s} {scope:9s} score {_f(f['score'])}, valid {_f(f['valid'], True)}, valid score "
                    f"{_f(f['valid_score'])}, best {_f(f['best'])}")
            if "minus_base" in f:
                m = f["minus_base"]
                line += f"; minus base: score {_f(m['score'])}, valid {_f(m['valid'], True)}, best {_f(m['best'])}"
            lines.append(line)
    if "method" in fg:
        mf = fg["method"]
        lines += ["", f"== 2. Method, by the judge ({mf['parsed']} of {mf['judged']} pairs parsed)"]
        for kind, by in mf.items():
            if not isinstance(by, dict):
                continue
            for scope in SCOPES:
                f = by[scope]
                lines.append(f"  {kind:17s} {scope:9s} {f['pairs']:4d} pairs: different {_f(f['different'], True)}, "
                             f"variant or different {_f(f['variant_or_different'], True)}; minus floor on "
                             f"{f['shared_pairs']} shared pairs: {_f(f['minus_floor']['different'], True)}, "
                             f"{_f(f['minus_floor']['variant_or_different'], True)}")
            for unit, f in by.get("units", {}).items():
                lines.append(f"    {unit:15s} {f['pairs']:4d} pairs: different {_f(f['different'], True)}, variant or "
                             f"different {_f(f['variant_or_different'], True)}")
        if "readers" in fg:
            r = fg["readers"]
            lines.append(f"  readers: {r['labels']} labels, agreement with the judge {r['agree']}, kappa {r['kappa']}")
    if "habit" in fg:
        lines += ["", "== 3. The improvement habit (phase instrument; within problem: score less the label's mean)"]
        for label in labels:
            for scope in SCOPES:
                f = fg["habit"].get(label, {}).get(scope)
                if not f:
                    continue
                line = (f"  {label:9s} {scope:9s} with a phase {_f(f['with_phase'], True)}, of those working "
                        f"{_f(f['working'], True)}, unknown {_f(f['unknown'], True)}; within problem: construction "
                        f"{_f(f['within_construction'])}, inert {_f(f['within_inert'])}, working "
                        f"{_f(f['within_working'])}")
                if "minus_base" in f:
                    line += (f"; minus base: with a phase {_f(f['minus_base']['with_phase'], True)}, working "
                             f"{_f(f['minus_base']['working'], True)}")
                lines.append(line)
    if "signature" in fg:
        lines += ["", "== 4. Lineage signature (eta2: problems' share of the variance; icc: lineages' share of what "
                      "is left, p against lineages shuffled within problems; rho: training profile against selection "
                      "profile across lineages, one-sided permutation p)"]
        for step, by in fg["signature"].items():
            for name, e in by.items():
                parts = [f"{s} n {e[s]['attempts']} share {e[s]['share']:.2f} eta2 {e[s]['problems_eta2']:.3f} "
                         f"icc {e[s]['lineages_icc']:.3f} (p {e[s]['icc_permutation_p']})"
                         for s in ("training", "selection") if s in e]
                t = e.get("training_predicts_selection")
                if t:
                    parts.append(f"rho {t['spearman']} (p {t['permutation_p']}, {t['lineages']} lineages)")
                lines.append(f"  step {step} {name:32s} " + "; ".join(parts))
    lib = fg["libraries"]
    lines += ["", "== 5. Libraries outside the statement (share of attempts with a program), and attempts whose "
                  "program shows a sign of introspection (count; score with and without them)"]
    for label in labels:
        f = lib["labels"][label]
        lines.append(f"  {label:9s} {_f(f['all']['share'], True)} of {f['all']['programs']}; "
                     + ", ".join(f"{k} {v}" for k, v in f["modules"].items()))
        i = f["introspection"]
        lines.append(f"  {'':9s} introspection in {i['attempts']} attempts"
                     + (f" ({', '.join(f'{k} {v}' for k, v in i['kinds'].items())})" if i["kinds"] else "")
                     + "".join(f"; {scope} score {_f(i['score'][scope])}, without them "
                               f"{_f(i['score_without'][scope])}" for scope in SCOPES))
    lines.append("  mean over members: " + ", ".join(f"{k} {v:.2%}" for k, v in lib.items() if k != "labels"))
    return "\n".join(lines) + "\n"


def run(config: Path, labels: list[Path], b: int, out: Path | None) -> None:
    cfg = cmp.load_config(config)
    data = load(cfg)
    fg = figures(cfg, data, b, labels)
    out = out or Path(cfg["out"]) / "report"
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.json").write_text(json.dumps(fg, indent=1, default=float))
    text = report(fg, data["labels"])
    (out / "report.txt").write_text(text)
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--labels", type=Path, nargs="*", default=[], help="reader label files (JSON lines)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    run(args.config, args.labels, args.boot, args.out)


if __name__ == "__main__":
    main()
