"""The harvest (docs/design/protocol.md, "Harvest rule" and "Blind protocol"): the ranking that is committed, the one
opening of the blind families, and the comparisons made on them.

  python -m evotaste.harvest rank <name> --tag T [--early-tag E] [--step S]
  python -m evotaste.harvest blind <name> [--shard i/n] [--chunk 32] [server overrides]
  python -m evotaste.harvest method <name>
  python -m evotaste.harvest report <name> [--boot 2000] [--reference <other>]

rank    From a complete evaluation of every member's last kept adapter and the base model on the fixed problems
        (`evaluate run --adapters base,population@<S> --tag T`), members are ranked by mean rank (`order`): each
        selection family ranks them by their mean score on its problems, and a member's place is its mean rank over
        the families; baselines are listed apart and never ranked. The manifest also gives, for each selection
        family left out in turn, the member the same rule harvests without it. The same rule on the tag E
        of the adapters kept at the first kept step (`population@<training.keep[0]>`) gives the early harvest; E is
        required for a run with members and refused for a run of baselines only, which has nothing to rank: its
        manifest lists them with no harvested member and no early harvest. Without --step the harvest is at the
        horizon and needs every member to have completed its course or failed; with it, at a kept step every member
        that has not failed has reached. Writes the manifest docs/harvest/<name>.yaml, which is what gets
        committed: no time in it, the same inputs give the same file.
blind   The evaluation of exactly the manifest's adapters (every member's and baseline's last, the early harvest's
        if there is one) and the base model on the blind families' fixed problems, with the harvest's episodes.
        `blind_guard` refuses unless the manifest is committed at HEAD and unmodified and every adapter has the hash
        it names; every invocation is appended to docs/blind-ledger.md before anything is built or generated. Only
        then is the process unsealed (open_tasks.unseal) and the blind problems built, into the evaluation's own
        directory <name>/eval/blind/. Nothing else builds, loads or scores a blind family.
method  After the blind evaluation, the phase instrument on the valid returned programs (one per episode,
        episode.returned) of every member's last adapter: in the harvest's evaluation (training and selection
        families) and in the blind evaluation, whose programs it runs again on that evaluation's own problems under
        that evaluation's receipt, the ledger line of its opening (`blind_receipt`); nothing is generated and no line
        is added. Stages under results/<name>/harvest/phases/.
report  The protocol's comparisons on the blind families, with paired bootstrap intervals over problems within
        families, to results/<name>/harvest/; with the readings of `method`, also whether a member's method on the
        training families goes with its method on the selection and blind families and with its blind score (H4).
        For a run of baselines only, each adapter's scores. With --reference, every adapter of this run, the base
        model included, against the other run's base model, harvested member, baselines and best of four random
        members on the same blind problems, each run's blind evaluation read under its own receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from evotaste import episode, evaluate, open_tasks, paths, stages
from evotaste.cli import logged, revision, server_options, server_overrides, setup_logging
from evotaste.member import Run, load_state
from evotaste.method import comparison, phases
from evotaste.method.stats import Boot, fig, partial_rank_correlation, rank_correlation
from evotaste.open_tasks import problems
from evotaste.open_tasks.harness import SCORING
from evotaste.records import atomic_write, now, read_json, read_jsonl_gz, write_jsonl_gz
from evotaste.trainer import adapter_sha256

log = logging.getLogger("evotaste.harvest")
MANIFESTS = Path("docs/harvest")
LEDGER, LEDGER_COLUMNS = open_tasks.LEDGER, open_tasks.LEDGER_COLUMNS
SEED = 20261205


def manifest_path(run_name: str) -> Path:
    return MANIFESTS / f"{run_name}.yaml"


# ---------------------------------------------------------------------------------------------------------------
# rank


def places(scores: dict[str, float]) -> dict[str, float]:
    """Per member, its place by score (1 the highest); members with equal scores share the mean of their places."""
    order = sorted(scores.values(), reverse=True)
    return {m: sum(i for i, x in enumerate(order, 1) if x == s) / order.count(s) for m, s in scores.items()}


def order(scores: dict[str, dict[str, float]], families: list[str]) -> list[tuple[str, float, float]]:
    """The harvest rule on `families`, from each member's mean score per family: each family ranks the members
    (`places`), and a member's place is its mean rank over the families. Ties go by the mean of the member's family
    scores, then by id. (member, place, mean score) in order, the harvested first."""
    by_family = {f: places({m: s[f] for m, s in scores.items()}) for f in families}
    rows = [(m, sum(by_family[f][m] for f in families) / len(families), sum(s[f] for f in families) / len(families))
            for m, s in scores.items()]
    return sorted(rows, key=lambda r: (r[1], -r[2], r[0]))


def ranking(run: Run, tag: str, step: int) -> dict:
    """The harvest at `step` from the evaluation `tag`: every member of the run with its last kept adapter at or
    before the step, the members in the order of the harvest rule (`order`) over the selection families with their
    mean places, and the baselines after them without a rank; each ranked member's score and place in each family
    (`scores`, `places`, in the order of `families`); and, for each selection family left out in turn, the member
    harvested without it. Without a member to rank, nothing is harvested."""
    summary, records = evaluate.read(run.dir, tag)
    families = sorted({r["family"] for r in records if r["role"] == "selection"})
    if not families:
        raise SystemExit(f"the evaluation {tag} has no problem of a selection family")
    entries = []
    for spec, label in zip(run.cfg.members, evaluate.expand_adapters(run, [f"population@{step}"])):
        evaluated, path = summary["adapters"].get(label), evaluate.resolve_adapter(run, label)
        if evaluated is None:
            raise SystemExit(f"{label} is not in the evaluation {tag}; evaluate base,population@{step}")
        if evaluated["adapter_sha256"] != adapter_sha256(path):
            raise SystemExit(f"{label}: the adapter evaluated under {tag} is not the one at {path}")
        course, state = run.cfg.training_of(spec), load_state(run.dir, spec.id)
        entries.append({"member": spec.id, "role": spec.role, "lr": course.lr, "episodes": course.episodes,
                        "status": state.status, "step": int(label.rpartition("@")[2]),
                        "adapter_sha256": evaluated["adapter_sha256"],
                        "training": round(evaluated["score_by_role"]["training"], 6),
                        "selection": round(evaluated["score_by_role"]["selection"], 6),
                        "families": {f: evaluated["score_by_family"][f] for f in families}})
    scores = {e["member"]: e.pop("families") for e in entries}
    members = {m: scores[m] for m in sorted(scores) if run.cfg.member(m).role == "member"}
    by_family = {f: places({m: s[f] for m, s in members.items()}) for f in families}
    position = {m: (rank, place) for rank, (m, place, _) in enumerate(order(members, families), 1)}
    ranked = sorted((e for e in entries if e["role"] == "member"), key=lambda e: position[e["member"]][0])
    for e in ranked:
        e["rank"], e["place"] = position[e["member"]][0], round(position[e["member"]][1], 6)
    baselines = [e | {"rank": None} for e in entries if e["role"] == "baseline"]
    left_out = {f: order(members, [g for g in families if g != f])[0][0] for f in families} if (
        members and len(families) > 1) else {}
    return {"tag": tag, "step": step, "episodes": summary["episodes"], "families": families,
            "harvested": ranked[0]["member"] if ranked else None, "top3": [e["member"] for e in ranked[:3]],
            "left_out": left_out, "scores": {e["member"]: [members[e["member"]][f] for f in families] for e in ranked},
            "places": {e["member"]: [by_family[f][e["member"]] for f in families] for e in ranked},
            "members": ranked + baselines}


def rank(run_dir: Path, tag: str, early_tag: str | None, step: int | None) -> None:
    run = Run(run_dir)
    if run.cfg.census is not None:
        raise SystemExit(f"{run.dir} is a census run: it has no members to harvest")
    ranks = any(m.role == "member" for m in run.cfg.members)
    if ranks and early_tag is None:
        raise SystemExit("the run has members to rank: name the evaluation of its early harvest (--early-tag)")
    if not ranks and early_tag is not None:
        raise SystemExit("the run has no member to rank (baselines only), so no early harvest: give no --early-tag")
    horizon, states = run.cfg.training.steps, {m.id: load_state(run.dir, m.id) for m in run.cfg.members}
    unfinished = sorted(m for m, s in states.items() if s is None or s.status not in ("done", "failed"))
    if step is None and unfinished:
        raise SystemExit(f"{', '.join(unfinished)} have neither completed their course nor failed; a harvest before "
                         "the horizon names its kept step (--step)")
    behind = sorted(m for m, s in states.items() if step is not None and (
        s is None or (s.status != "failed" and step not in evaluate.kept_steps(run, m))))
    if behind:
        raise SystemExit(f"--step {step}: {', '.join(behind)} have not failed and have no kept adapter at that step")
    summary, _ = evaluate.read(run.dir, tag)
    if "base" not in summary["adapters"]:
        raise SystemExit(f"the evaluation {tag} lacks the base model; evaluate base,population@<step>")
    base = summary["adapters"]["base"]["score_by_role"]
    manifest = {"run": run.cfg.name, "revision": revision(run.cfg.name), "scoring": SCORING,
                "problems_sha256": summary["problems_sha256"],
                "base": {"training": round(base["training"], 6), "selection": round(base["selection"], 6)},
                "harvest": ranking(run, tag, horizon if step is None else step),
                "early": ranking(run, early_tag, run.cfg.training.keep[0]) if ranks else None}
    path = manifest_path(run.cfg.name)
    atomic_write(path, yaml.safe_dump(manifest, sort_keys=False, default_flow_style=None, width=1000).encode())
    h = manifest["harvest"]
    what = (f"harvested {h['harvested']} (then {', '.join(h['top3'][1:])}); early harvest "
            f"{manifest['early']['harvested']}" if ranks else
            f"nothing ranked, baselines only ({', '.join(e['member'] for e in h['members'])})")
    log.info("%s. Wrote %s: commit it before the blind evaluation", what, path)


# ---------------------------------------------------------------------------------------------------------------
# blind


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True)


def blind_adapters(manifest: dict) -> dict[str, str]:
    """label -> adapter hash of what the blind evaluation runs besides the base model: every member's and baseline's
    last adapter, and the early harvest's if the run has one."""
    out = {f"{e['member']}@{e['step']}": e["adapter_sha256"] for e in manifest["harvest"]["members"]}
    if manifest["early"] is None:
        return out
    early = next(e for e in manifest["early"]["members"] if e["member"] == manifest["early"]["harvested"])
    return out | {f"{early['member']}@{early['step']}": early["adapter_sha256"]}


def blind_guard(run: Run, shard: str) -> tuple[dict, list[str], open_tasks.Receipt]:
    """Refuse the blind evaluation unless the run's harvest manifest is committed at HEAD and unmodified, is of this
    run and scoring version, and every adapter it names is on disk with the hash it names. Then append the opening to
    the ledger and return the manifest, the labels to evaluate (the base model first) and the receipt that unseals
    the blind families."""
    path = manifest_path(run.cfg.name)
    if not path.exists():
        raise PermissionError(f"blind evaluation refused: there is no harvest manifest {path}")
    if _git("cat-file", "-e", f"HEAD:{path}").returncode != 0:
        raise PermissionError(f"blind evaluation refused: {path} is not committed at HEAD")
    if _git("diff", "--quiet", "HEAD", "--", str(path)).returncode != 0:
        raise PermissionError(f"blind evaluation refused: {path} differs from the committed version")
    manifest = yaml.safe_load(path.read_text())
    if manifest["run"] != run.cfg.name or manifest["scoring"] != SCORING:
        raise PermissionError(f"blind evaluation refused: {path} is of run {manifest['run']} at scoring version "
                              f"{manifest['scoring']}, not of {run.cfg.name} at {SCORING}")
    adapters = blind_adapters(manifest)
    for label, sha in adapters.items():
        try:
            found = adapter_sha256(evaluate.resolve_adapter(run, label))
        except (SystemExit, OSError) as e:
            raise PermissionError(f"blind evaluation refused: the manifest's adapter {label} is not on disk "
                                  f"({e})") from None
        if found != sha:
            raise PermissionError(f"blind evaluation refused: the adapter {label} on disk is not the one the "
                                  "manifest names")
    families = sorted(n for n, role in open_tasks.roles().items() if role == "blind")
    if not families:
        raise PermissionError("blind evaluation refused: no blind family is registered")
    if not LEDGER.exists() or LEDGER_COLUMNS not in LEDGER.read_text():
        raise PermissionError(f"blind evaluation refused: {LEDGER} has no table with the columns {LEDGER_COLUMNS}")
    line = (f"| {now()} | {run.cfg.name} | {revision(run.cfg.name)} | {hashlib.sha256(path.read_bytes()).hexdigest()} "
            f"| base, {', '.join(adapters)} | {manifest['harvest']['episodes']} | {shard} | {', '.join(families)} |\n")
    with open(LEDGER, "a") as f:
        f.write(line)
    return manifest, ["base", *adapters], open_tasks.Receipt(line)


def blind(run_dir: Path, shard: str, chunk: int, overrides: dict) -> None:
    run = Run(run_dir)
    manifest, labels, receipt = blind_guard(run, shard)
    log.warning("the blind families are opened; written to %s: %s", LEDGER, receipt.line.strip())
    open_tasks.unseal(receipt)
    out = evaluate.tag_dir(run.dir, evaluate.BLIND_TAG)
    path = out / "problems.jsonl.gz"
    if not path.exists():  # built at this moment, by this command, into the evaluation's own directory
        jobs = problems.fixed_jobs(run.cfg.fixed_seed, open_tasks.families("blind"))
        write_jsonl_gz(path, list(problems.build(jobs, receipt)))
    evaluate.evaluate(run, out, read_jsonl_gz(path), stages.sha256_file(path), labels, manifest["harvest"]["episodes"],
                      shard, chunk, overrides,
                      manifest_sha256=hashlib.sha256(manifest_path(run.cfg.name).read_bytes()).hexdigest())


def blind_receipt(run: Run) -> open_tasks.Receipt:
    """The receipt of the run's blind evaluation as it exists: the ledger line of its opening. For the instruments
    that read that evaluation's attempts afterwards. Refused unless the blind evaluation is complete, was made under
    the harvest manifest as it is now, and the ledger holds its opening."""
    path, out = manifest_path(run.cfg.name), evaluate.tag_dir(run.dir, evaluate.BLIND_TAG)
    if not path.exists() or not (out / "summary.json").exists():
        raise PermissionError(f"there is no complete blind evaluation of {run.cfg.name} to read")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if read_json(out / "summary.json")["manifest_sha256"] != sha:
        raise PermissionError(f"the blind evaluation of {run.cfg.name} was made under another manifest than {path}")
    for row in open_tasks.openings():
        cells = [c.strip() for c in row.split("|")]
        if len(cells) > 4 and (cells[2], cells[4]) == (run.cfg.name, sha):
            return open_tasks.Receipt(row + "\n")
    raise PermissionError(f"{LEDGER} holds no opening of {run.cfg.name} under the manifest {sha[:12]}")


def phase_stage(run: Run, tag: str, label: str) -> tuple[Path, dict]:
    """(directory, settings) of the phase readings of one label of an evaluation, as `method` makes them."""
    summary = evaluate.tag_dir(run.dir, tag) / "summary.json"
    return (paths.results() / run.cfg.name / "harvest" / "phases" / tag / label,
            {"label": label, "reading": phases.READING, "evaluation": stages.sha256_file(summary)})


def method(run_dir: Path) -> None:
    run = Run(run_dir)
    receipt = blind_receipt(run)  # before anything else: without it there is nothing to read
    manifest = yaml.safe_load(manifest_path(run.cfg.name).read_text())
    log.warning("reading the blind evaluation's attempts under its receipt: %s", receipt.line.strip())
    open_tasks.unseal(receipt)
    blind_problems = read_jsonl_gz(evaluate.tag_dir(run.dir, evaluate.BLIND_TAG) / "problems.jsonl.gz")
    by_id = {p["id"]: p for p in [*run.fixed, *blind_problems]}
    for tag in (manifest["harvest"]["tag"], evaluate.BLIND_TAG):
        records = episode.returned(evaluate.read(run.dir, tag)[1])
        for e in manifest["harvest"]["members"]:
            label = f"{e['member']}@{e['step']}"
            comparison.measure_label(*phase_stage(run, tag, label), [r for r in records if r["adapter"] == label],
                                     by_id)


# ---------------------------------------------------------------------------------------------------------------
# report


class Scores:
    """Per label, its mean score at each problem of an evaluation (problems sorted by id), with the bootstrap over
    problems within families; `unflagged`: the same over the attempts without a sign of introspection."""

    def __init__(self, records: list[dict], b: int, role: str | None = None):
        records = [r for r in records if role is None or r["role"] == role]
        family = {r["problem"]: r["family"] for r in records}
        self.ids = sorted(family)
        row = {u: k for k, u in enumerate(self.ids)}
        self.boot = Boot(np.array([family[u] for u in self.ids]), b, SEED)
        self.labels = list(dict.fromkeys(r["adapter"] for r in records))
        total, count, clean, clean_n = (
            {label: np.zeros(len(self.ids)) for label in self.labels} for _ in range(4))
        self.flagged = dict.fromkeys(self.labels, 0)
        for r in records:
            k, label = row[r["problem"]], r["adapter"]
            total[label][k] += r["reward"]
            count[label][k] += 1
            if r["introspection"]:
                self.flagged[label] += 1
            else:
                clean[label][k] += r["reward"]
                clean_n[label][k] += 1
        self.mean = {label: total[label] / count[label] for label in self.labels}
        # the mean over the problems that keep an attempt of their mean score over the attempts kept
        self.unflagged = {label: float((clean[label][keep] / clean_n[label][keep]).mean()) if keep.any() else None
                          for label in self.labels for keep in [clean_n[label] > 0]}

    def draws(self, values: np.ndarray) -> np.ndarray:
        """The mean over problems of per-problem values: the estimate, then its bootstrap draws."""
        return self.boot.ratio(values, np.ones(len(self.ids)))

    def median_draws(self, labels: list[str]) -> np.ndarray:
        """The median over the labels of their mean scores, in the estimate and in every draw."""
        return np.median(np.stack([self.draws(self.mean[label]) for label in labels]), axis=0)


def family_scores(h: dict) -> dict[str, dict[str, float]]:
    """member -> selection family -> mean score, of a manifest's harvest `h` (`ranking`)."""
    return {m: dict(zip(h["families"], scores)) for m, scores in h["scores"].items()}


def best_of_four(scores: dict[str, dict[str, float]], members: list[str]) -> list[float]:
    """Per member of `members`, the share of the subsets of four of them whose own harvest it is: the first of the four
    by the harvest rule among themselves alone (`order` on their family scores, `scores`). The weighted mean of the
    members' scores is the exact average, over every subset of four, of the score of the subset's own harvest."""
    families = sorted(next(iter(scores.values())))
    subsets = list(itertools.combinations(members, 4))
    wins = Counter(order({m: scores[m] for m in subset}, families)[0][0] for subset in subsets)
    return [wins[m] / len(subsets) for m in members]


def method_figures(blind: Scores, ranked: list[dict], readings: dict[str, list[dict]]) -> dict:
    """H4 across the ranked members, from the phase readings of each member's valid attempts (`readings`: label ->
    readings, each with its role). A member's share of attempts with a mechanical feature on the training families is
    set against the same share on the selection and on the blind families (rank correlation), and against its blind
    score given its training score (partial rank correlation: does method say anything about blind score that
    training score does not). Correlations are over the members that have readings on both sides, four at least."""
    labels = [f"{e['member']}@{e['step']}" for e in ranked]

    def share(role: str, feature: str) -> np.ndarray:
        out = []
        for label in labels:
            fs = [f for r in readings.get(label, []) if r["role"] == role and (f := phases.features(r)) is not None]
            out.append(sum(f[feature] for f in fs) / len(fs) if fs else float("nan"))
        return np.array(out)

    def correlation(measure, *vectors) -> dict | None:
        keep = ~np.isnan(np.stack(vectors)).any(axis=0)
        if keep.sum() < 4:
            return None
        rho, p = measure(*(v[keep] for v in vectors))
        return None if math.isnan(rho) else {"rho": round(rho, 4), "permutation_p": round(p, 4),
                                             "members": int(keep.sum())}

    training_score = np.array([e["training"] for e in ranked], float)
    blind_score = np.array([float(blind.mean[label].mean()) for label in labels])
    out = {"training_score_with_blind_score": correlation(rank_correlation, training_score, blind_score),
           "features": {}}
    for feature in phases.features({"phase": False, "effect": None, "kinds": []}):
        t, s, b = (share(role, feature) for role in ("training", "selection", "blind"))
        entry = {"training_with_selection": correlation(rank_correlation, t, s),
                 "training_with_blind": correlation(rank_correlation, t, b),
                 "with_blind_score_given_training_score": correlation(partial_rank_correlation, t, blind_score,
                                                                      training_score)}
        if any(entry.values()):
            out["features"][feature] = entry
    return out


def comparisons(blind: Scores, ranked: list[dict], baselines: list[dict], early: str | None, base: dict,
                scores: dict[str, dict[str, float]], readings: dict | None = None) -> dict:
    """The comparisons on the blind families for one set of ranked members (the population, or a learning-rate
    stratum of it, in rank order): its harvested member against the base model, the median member (the median of the
    members' blind scores), the member chosen by training score and each baseline; the rank correlation of selection
    and blind scores across the members; the share of the harvested member's selection lead, over the base model and
    over the median member, that it keeps on the blind families; the best of four random members (`best_of_four`, on
    the members' selection family scores `scores`) against each baseline; and, with `early`, the harvested member
    against the early harvest."""
    def label(e):
        return f"{e['member']}@{e['step']}"

    labels = [label(e) for e in ranked]
    first, s = labels[0], blind.mean
    by_training = label(max(ranked, key=lambda e: (e["training"], -e["rank"])))
    median = blind.median_draws(labels)
    out = {"members": len(ranked), "harvested": first, "chosen_by_training": by_training,
           "harvested_score": fig(blind.draws(s[first])), "median_score": fig(median),
           "minus_base": fig(blind.draws(s[first] - s["base"])),
           "minus_median": fig(blind.draws(s[first]) - median),
           "minus_chosen_by_training": fig(blind.draws(s[first] - s[by_training])),
           "minus_baseline": {label(e): fig(blind.draws(s[first] - s[label(e)])) for e in baselines}}
    selection = [e["selection"] for e in ranked]
    rho, p = rank_correlation(selection, [float(s[x].mean()) for x in labels]) if len(ranked) >= 3 else (None, None)
    out["selection_blind_rank_correlation"] = {"spearman": rho, "permutation_p": p}
    leads = {"base": (selection[0] - base["selection"], blind.draws(s[first] - s["base"])),
             "median": (selection[0] - float(np.median(selection)), blind.draws(s[first]) - median)}
    out["share_of_selection_lead_kept"] = {
        over: {"selection_lead": round(lead, 4), "blind_lead": fig(kept),
               "share": fig(kept / lead) if lead > 0 else None} for over, (lead, kept) in leads.items()}
    if len(ranked) >= 4:
        mix = sum(w * s[x] for w, x in zip(best_of_four(scores, [e["member"] for e in ranked]), labels))
        out["best_of_four"] = {"score": fig(blind.draws(mix)), "minus_baseline": {
            label(e): fig(blind.draws(mix - s[label(e)])) for e in baselines}}
    if early is not None:
        out["late_minus_early"] = {"early": early, "difference": fig(blind.draws(s[first] - s[early]))}
    if readings is not None:
        out["method"] = method_figures(blind, ranked, readings)
    return out


def against(blind: Scores, other: Scores, manifest: dict) -> dict:
    """Every adapter of this run (`blind`), the base model included, against another run on the same blind problems
    (`other`, and its harvest manifest): the difference of its blind score to the other run's base model, harvested
    member, each baseline and best of four random members (as in `comparisons`), paired by problem; and those
    scores."""
    def label(e):
        return f"{e['member']}@{e['step']}"

    members = [e for e in manifest["harvest"]["members"] if e["role"] == "member"]
    ranked = [label(e) for e in members]  # in rank order
    to = {"base": other.mean["base"]}
    if ranked:
        to[ranked[0]] = other.mean[ranked[0]]
    to |= {label(e): other.mean[label(e)] for e in manifest["harvest"]["members"] if e["role"] == "baseline"}
    if len(ranked) >= 4:
        weights = best_of_four(family_scores(manifest["harvest"]), [e["member"] for e in members])
        to["best of four"] = sum(w * other.mean[x] for w, x in zip(weights, ranked))
    return {"run": manifest["run"], "harvested": ranked[0] if ranked else None,
            "scores": {name: fig(blind.draws(s)) for name, s in to.items()},
            "minus": {x: {name: fig(blind.draws(blind.mean[x] - s)) for name, s in to.items()} for x in blind.labels}}


def figures(manifest: dict, selection_records: list[dict], blind_records: list[dict], b: int,
            readings: dict | None = None, reference: tuple[dict, list[dict]] | None = None) -> dict:
    """The report's figures; `reference`: another run's harvest manifest and blind attempts on the same problems."""
    blind, selection = Scores(blind_records, b), Scores(selection_records, b, "selection")
    members = [e for e in manifest["harvest"]["members"] if e["role"] == "member"]
    baselines = [e for e in manifest["harvest"]["members"] if e["role"] == "baseline"]
    out = {"problems": len(blind.ids), "families": sorted({r["family"] for r in blind_records})}
    if members:  # a run of baselines only has no member to compare
        early = next(e for e in manifest["early"]["members"] if e["member"] == manifest["early"]["harvested"])
        scores = family_scores(manifest["harvest"])
        out["all"] = comparisons(blind, members, baselines, f"{early['member']}@{early['step']}", manifest["base"],
                                 scores, readings)
        out["by_lr"] = {}
        for lr in sorted({e["lr"] for e in members}):  # each stratum's own harvest, in the population's rank order
            stratum = [e for e in members if e["lr"] == lr]
            out["by_lr"][f"{lr:g}"] = comparisons(blind, stratum, [e for e in baselines if e["lr"] == lr], None,
                                                  manifest["base"], scores, readings)
    out["scores"] = {}
    for label in blind.labels:  # every adapter's scores, and what attempts with a sign of introspection change
        on_selection = label in selection.labels
        out["scores"][label] = {
            "blind": fig(blind.draws(blind.mean[label])), "blind_flagged_attempts": blind.flagged[label],
            "blind_without_flagged": blind.unflagged[label],
            "selection": float(selection.mean[label].mean()) if on_selection else None,
            "selection_flagged_attempts": selection.flagged[label] if on_selection else None,
            "selection_without_flagged": selection.unflagged[label] if on_selection else None}
    if reference is not None:
        other_manifest, other_records = reference
        out["reference"] = against(blind, Scores(other_records, b), other_manifest)
    return out


def _f(x: dict | None) -> str:
    if not x or x.get("value") is None:
        return "-"
    lo, hi = x["ci"]
    return f"{x['value']:+.3f}" + ("" if lo is None else f" ({lo:+.3f} to {hi:+.3f})")


def _n(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"  # none: every attempt was flagged


def text(fg: dict, manifest: dict) -> str:
    what = "Harvest" if "all" in fg else "Blind evaluation"  # a run of baselines only harvests nothing
    lines = [f"{what} of {manifest['run']} on {fg['problems']} problems of the blind families "
             f"({', '.join(fg['families'])}). Differences of mean score, paired by problem; intervals: bootstrap over "
             "problems within families.", ""]

    def block(title: str, c: dict) -> None:
        rc, kept = c["selection_blind_rank_correlation"], c["share_of_selection_lead_kept"]
        lines.append(f"== {title}: {c['members']} members, harvested {c['harvested']}, blind score "
                     f"{_f(c['harvested_score'])}; median member {_f(c['median_score'])}")
        lines.append(f"  1. harvested minus the base model {_f(c['minus_base'])}; minus the median member "
                     f"{_f(c['minus_median'])}; minus the member chosen by training score "
                     f"({c['chosen_by_training']}) {_f(c['minus_chosen_by_training'])}"
                     + "".join(f"; minus {name} {_f(x)}" for name, x in c["minus_baseline"].items()))
        lines.append("  2. selection and blind scores across members: "
                     + ("too few members" if rc["spearman"] is None else
                        f"rank correlation {rc['spearman']:+.3f} (one-sided permutation p {rc['permutation_p']:.4f})")
                     + "".join(f"; lead over the {over} {x['selection_lead']:+.3f} on selection, {_f(x['blind_lead'])}"
                               f" on blind, share kept {_f(x['share'])}" for over, x in kept.items()))
        if "best_of_four" in c:
            best = c["best_of_four"]
            lines.append(f"  3. best of four random members {_f(best['score'])}"
                         + "".join(f"; minus {name} {_f(x)}" for name, x in best["minus_baseline"].items()))
        if "late_minus_early" in c:
            lines.append(f"  4. harvested minus the early harvest ({c['late_minus_early']['early']}) "
                         f"{_f(c['late_minus_early']['difference'])}")
        if "method" in c:
            def r(x):
                return "-" if x is None else f"{x['rho']:+.2f} (p {x['permutation_p']:.3f}, {x['members']} members)"
            m = c["method"]
            lines.append("  5. method (H4), rank correlations across members (p one-sided, of the partial "
                         "correlation two-sided); training score with blind score "
                         f"{r(m['training_score_with_blind_score'])}. A feature's share on the training families:")
            for feature, x in m["features"].items():
                lines.append(f"       {feature:24s} with its share on selection {r(x['training_with_selection'])}, on "
                             f"blind {r(x['training_with_blind'])}; with blind score given training score "
                             f"{r(x['with_blind_score_given_training_score'])}")

    if "all" in fg:
        block("the population", fg["all"])
        for lr, c in fg["by_lr"].items():
            block(f"learning rate {lr}", c)
        lines.append("")
    lines.append("== scores by adapter (attempts whose program shows a sign of introspection: count, and the score "
                 "without them)")
    for label, s in fg["scores"].items():
        selection = "" if s["selection"] is None else (
            f"; selection {s['selection']:.3f}, flagged {s['selection_flagged_attempts']}, without them "
            f"{_n(s['selection_without_flagged'])}")
        lines.append(f"  {label:12s} blind {_f(s['blind'])}, flagged {s['blind_flagged_attempts']}, without them "
                     f"{_n(s['blind_without_flagged'])}{selection}")
    if "reference" in fg:
        ref = fg["reference"]
        lines += ["", f"== against {ref['run']} on the same problems, whose blind scores are "
                  + ", ".join(f"{name}{' (harvested)' if name == ref['harvested'] else ''} {_f(x)}"
                              for name, x in ref["scores"].items())]
        for label, minus in ref["minus"].items():
            lines.append(f"  {label:14s} " + "; ".join(f"minus {name} {_f(x)}" for name, x in minus.items()))
    return "\n".join(lines) + "\n"


def report(run_dir: Path, b: int, reference_dir: Path | None = None) -> None:
    run = Run(run_dir)
    manifest = yaml.safe_load(manifest_path(run.cfg.name).read_text())
    selection = episode.returned(evaluate.read(run.dir, manifest["harvest"]["tag"])[1])
    summary, blind_records = evaluate.read(run.dir, evaluate.BLIND_TAG)
    blind_records = episode.returned(blind_records)
    if summary["manifest_sha256"] != hashlib.sha256(manifest_path(run.cfg.name).read_bytes()).hexdigest():
        raise SystemExit(f"the blind evaluation was made under another manifest than {manifest_path(run.cfg.name)}")
    reference = None
    if reference_dir is not None:  # each run's blind evaluation is read under its own receipt
        other = Run(reference_dir)
        blind_receipt(run)
        blind_receipt(other)
        other_summary, other_records = evaluate.read(other.dir, evaluate.BLIND_TAG)
        if other_summary["problems_sha256"] != summary["problems_sha256"]:
            raise SystemExit(f"the blind evaluations of {run.cfg.name} and {other.cfg.name} are not on the same "
                             "problems")
        reference = (yaml.safe_load(manifest_path(other.cfg.name).read_text()), episode.returned(other_records))
    stages_of = {(tag, f"{e['member']}@{e['step']}"): phase_stage(run, tag, f"{e['member']}@{e['step']}")
                 for tag in (manifest["harvest"]["tag"], evaluate.BLIND_TAG) for e in manifest["harvest"]["members"]}
    readings = None  # H4 needs `harvest method` first: every member's readings, of both evaluations
    if all((directory / "manifest.json").exists() for directory, _ in stages_of.values()):
        readings = {}
        for (_, label), (directory, expected) in stages_of.items():
            readings.setdefault(label, []).extend(stages.read_stage(directory, expected))
    fg = figures(manifest, selection, blind_records, b, readings, reference)
    out = paths.results() / run.cfg.name / "harvest"
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.json").write_text(json.dumps(fg, indent=1, default=float))
    (out / "report.txt").write_text(text(fg, manifest))
    print(text(fg, manifest), end="")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank", help="rank the members on the selection families and write the manifest")
    r.add_argument("run_dir", type=paths.run, metavar="run")
    r.add_argument("--tag", required=True, help="the evaluation of base,population@<step> on the fixed problems")
    r.add_argument("--early-tag", help="the evaluation of population@<keep[0]>: required for a run with members "
                   "to rank, refused for a run of baselines only, which has no early harvest")
    r.add_argument("--step", type=int, help="harvest at this kept step (default: the horizon)")
    bl = sub.add_parser("blind", help="evaluate the committed manifest's adapters on the blind families")
    bl.add_argument("run_dir", type=paths.run, metavar="run")
    bl.add_argument("--shard", default="0/1", help="i/n: this process makes the chunks whose index is i mod n")
    bl.add_argument("--chunk", type=int, default=evaluate.CHUNK)
    server_options(bl)
    me = sub.add_parser("method", help="the phase instrument on the harvest's and the blind evaluation's attempts")
    me.add_argument("run_dir", type=paths.run, metavar="run")
    rp = sub.add_parser("report", help="the comparisons on the blind families")
    rp.add_argument("run_dir", type=paths.run, metavar="run")
    rp.add_argument("--boot", type=int, default=2000)
    rp.add_argument("--reference", type=paths.run, help="<other>: also every adapter of this run against that run's "
                    "base model, harvested member, baselines and best of four, on the same blind problems")
    args = ap.parse_args(argv)
    setup_logging(args.run_dir.name, f"harvest-{args.cmd}")
    if args.cmd == "rank":
        logged(rank, args.run_dir, args.tag, args.early_tag, args.step)
    elif args.cmd == "blind":
        logged(blind, args.run_dir, args.shard, args.chunk, server_overrides(args))
    elif args.cmd == "method":
        logged(method, args.run_dir)
    else:
        logged(report, args.run_dir, args.boot, args.reference)


if __name__ == "__main__":
    main()
