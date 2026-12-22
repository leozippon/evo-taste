"""How a model refines its program from what the sandbox says about it: the report on one adapter's episodes in an
evaluation (evotaste.evaluate). The census of the base model is its evaluation by episodes, without training:

  python -m evotaste.evaluate run <name> --adapters base --episodes 8 --tag T
  python -m evotaste.refine report <name> --tag T [--adapter base]

The report reads a complete evaluation and writes report.txt and figures.json to results/<name>/refine/<tag>/<adapter>/.
A gain over the given program can be nothing but picking among more attempts, since the program that counts after k
turns is the best of k and the given one by practice score. So the report sets it against the same choice without
feedback: the program that counts among the given one and the first attempts of k distinct episodes of the problem, by
`episode.counts` on their practice scores, averaged over the ordered choices (`best_first`), for k up to the number of
episodes. A first answer that was cut off at the token limit has no program, and first answers are cut off more often
than later ones, so the report gives the comparison a second time with like against like: only the episodes whose
first answer was complete, on both sides.

What an answer makes of the episode so far is read by five mechanical readings (`revisions`), which the run report
(evotaste.method.run_report) reads on the probes as well.

The blind evaluation is read by evotaste.harvest alone, under its receipt; the report refuses its tag.
"""

from __future__ import annotations

import argparse
import difflib
import itertools
import json
from pathlib import Path

import numpy as np

from evotaste import episode, evaluate, paths
from evotaste.method.stats import SEED, Boot, fig
from evotaste.open_tasks import problems
from evotaste.open_tasks.harness import OUTCOMES

BOOT = 1000  # bootstrap draws of the report
SCOPES = ("all", "training", "selection")
FAILURES = ("crash", "late", "invalid", "no program")  # the outcomes whose sequel the readings follow
READINGS = ("gain", "kept", "on_counting", "recovers", "time")  # revisions' readings of an answer


def _lines(program: str) -> list[str]:
    return [line.strip() for line in program.split("\n") if line.strip()]


def kept(before: str, after: str) -> float:
    """The share of the non-blank lines of program `before` that program `after` keeps: unchanged but for the spaces
    around them and in the same order (the matching blocks of difflib's sequence matcher)."""
    a = _lines(before)
    return sum(m.size for m in difflib.SequenceMatcher(None, a, _lines(after), autojunk=False).get_matching_blocks()) \
        / len(a)


def revisions(records: list[dict]) -> list[dict]:
    """Per answer (turn 1 on) of the episodes in `records`: its place (adapter and step where the records have them,
    problem, family, role, episode, turn), its outcome (`status`) and that of the answer before it (`before`, None at
    turn 1), and five readings of what it made of the episode so far, each None where it does not apply:

    gain         of a running answer, its hidden score less that of the program that counted before it;
    kept         of an answer with a program, the share of the last program before it that it keeps (`kept`);
    on_counting  of an answer with a program, when the program that counted before it is not the last one: 1 if it
                 keeps more of the program that counts than of the last one, 0 if less, 1/2 if as much;
    recovers     of an answer after a failed one (FAILURES), 1 if it runs, else 0;
    time         of a running answer, its mean share of the CPU time limit on the hidden instances.

    "Running" is the outcome ok: valid on every hidden instance, and reproducible."""
    episodes: dict[tuple, list[dict]] = {}
    for r in records:
        episodes.setdefault((r.get("adapter"), r.get("step"), r["problem"], r["episode"]), []).append(r)
    out = []
    for rs in episodes.values():
        rs = sorted(rs, key=lambda r: r["turn"])
        last = rs[0]  # the latest turn with a program: at first the given program
        for r in rs[1:]:
            before = rs[r["turn"] - 1]
            counting, runs, program = rs[before["counts"]], r["status"] == "ok", r["program"]
            share = on = None
            if program is not None:
                share = kept(last["program"], program)
                if counting is not last:
                    c = kept(counting["program"], program)
                    on = 1.0 if c > share else 0.0 if c < share else 0.5
                last = r
            failed = r["turn"] > 1 and before["status"] in FAILURES
            out.append({**{k: r[k] for k in ("adapter", "step") if k in r},
                        **{k: r[k] for k in ("problem", "family", "role", "episode", "turn", "status")},
                        "before": before["status"] if r["turn"] > 1 else None,
                        "gain": r["reward"] - counting["reward"] if runs else None, "kept": share, "on_counting": on,
                        "recovers": float(runs) if failed else None,
                        "time": (sum(x["cpu_s"] for x in r["instances"]) / len(r["instances"]) / problems.TIME_LIMIT_S
                                 if runs else None)})
    return out


def best_first(practice: np.ndarray, reward: np.ndarray, valid: np.ndarray, k: int,
               among: np.ndarray | None = None) -> np.ndarray:
    """Per problem (a row of the arrays: column 0 the given program, then a column per episode of its first attempt):
    the hidden reward and the valid share of the program that counts (episode.counts) among the given program and the
    first attempts of k distinct episodes by their practice scores, in the order chosen after the given program,
    averaged over the ordered choices. Rows 0 and 1 of the result. If `among` is given (shaped like the arrays), only
    the attempts it marks are chosen from, and a problem with fewer than k of them gets nan."""
    out = np.full((2, len(practice)), np.nan)
    for i, scores in enumerate(practice.tolist()):
        attempts = [j for j in range(1, len(scores)) if among is None or among[i, j]]
        if len(attempts) < k:
            continue
        picks = [order[episode.counts([scores[j] for j in order])]
                 for order in ((0, *o) for o in itertools.permutations(attempts, k))]
        out[:, i] = reward[i, picks].mean(), valid[i, picks].mean()
    return out


def figures(settings: dict, records: list[dict], b: int) -> dict:
    """Per scope (all problems, a role, a family) and turn (0: the given program): the valid share and mean reward of
    the turn's programs on the hidden instances and their mean practice score; the hidden reward of the program that
    counts if the episode stops there, its gain over the given program, its spread across a problem's episodes
    (sample standard deviation, best minus mean); the answers' tokens and share cut off. Per turn but the last: what
    the next turn makes of a program that is not valid and of one that is. Per k up to the episodes and the turns: the
    program that counts after k turns against the best of k first attempts and the given program (`best_first`), in
    hidden reward, their difference and valid shares; and the same with like against like (`complete_first`): only the
    episodes whose first answer was not cut off, on both sides, over the problems that have k of them. A first answer
    is cut off more often than a later one, and a cut-off answer has no program, so without this the first attempts
    carry a handicap the later turns do not. Means over problems of a problem's mean over its episodes, with the
    bootstrap over problems within families. Per turn too, the mean of each of the answers' readings (`revisions`) over
    the answers it applies to, and per failed outcome (FAILURES) the shares of the next answer's outcomes, with the
    bootstrap over problems."""
    meta = {r["problem"]: (r["family"], r["role"]) for r in records}
    ids = sorted(meta)
    row = {u: k for k, u in enumerate(ids)}
    fam, role = (np.array([meta[u][i] for u in ids], dtype=object) for i in (0, 1))
    boot = Boot(fam, b, SEED)
    shape = (len(ids), settings["episodes"], settings["turns"] + 1)
    a = {k: np.zeros(shape) for k in ("reward", "valid", "practice", "counts", "tokens", "cut")}
    for r in records:
        i = (row[r["problem"]], r["episode"], r["turn"])
        for k, v in (("reward", r["reward"]), ("valid", r["valid"]), ("practice", r["practice"]["reward"]),
                     ("counts", r["counts"]), ("tokens", r["completion_tokens"]),
                     ("cut", r["finish_reason"] != "stop")):
            a[k][i] = v
    kept, kept_valid = (np.take_along_axis(a[k], a["counts"].astype(int), axis=2) for k in ("reward", "valid"))
    # the given program (every episode is given the same), then the first attempts
    columns = [np.concatenate([a[k][:, :1, 0], a[k][:, :, 1]], axis=1) for k in ("practice", "reward", "valid")]
    ks = range(1, min(settings["episodes"], settings["turns"]) + 1)
    alone = [best_first(*columns, k) for k in ks]
    complete = a["cut"][:, :, 1] == 0  # by problem and episode: the first answer was not cut off
    count = complete.sum(1)
    among = np.concatenate([np.ones((len(ids), 1), bool), complete], axis=1)
    alike = [np.nan_to_num(best_first(*columns, k, among)[0]) for k in ks]
    revised = revisions(records)
    sums, ns = ({k: np.zeros((len(ids), shape[2])) for k in READINGS} for _ in range(2))
    follows = {f: np.zeros((len(ids), len(OUTCOMES))) for f in FAILURES}  # by problem and next outcome
    for x in revised:
        i = row[x["problem"]]
        for k in READINGS:
            if x[k] is not None:
                sums[k][i, x["turn"]] += x[k]
                ns[k][i, x["turn"]] += 1
        if x["before"] in FAILURES:
            follows[x["before"]][i, OUTCOMES.index(x["status"])] += 1

    def scope(m: np.ndarray) -> dict:
        def mean(x):  # x: per problem
            return fig(boot.ratio(np.where(m, x, 0.0), m.astype(float)))

        def share(num, den):
            return fig(boot.ratio(np.where(m, num, 0.0), np.where(m, den, 0.0)))

        returns = [mean(kept[:, :, t].mean(1)) for t in range(shape[2])]
        per_turn = [{"turn": t, **{k: mean(a[k][:, :, t].mean(1)) for k in ("valid", "reward", "practice")},
                     "returned": returns[t],
                     "gain": mean((kept[:, :, t] - a["reward"][:, :, 0]).mean(1)),
                     "sd": mean(kept[:, :, t].std(1, ddof=1)),
                     "best_minus_mean": mean(kept[:, :, t].max(1) - kept[:, :, t].mean(1)),
                     "tokens": mean(a["tokens"][:, :, t].mean(1)), "cut_off": mean(a["cut"][:, :, t].mean(1))}
                    for t in range(shape[2])]
        after = []
        for t in range(shape[2] - 1):
            v0, v1 = a["valid"][:, :, t], a["valid"][:, :, t + 1]
            r0, r1 = a["reward"][:, :, t], a["reward"][:, :, t + 1]
            bad, good = (1 - v0).sum(1), v0.sum(1)
            after.append({"turn": t, "not_valid": int(bad[m].sum()),
                          "valid_next": share(((1 - v0) * v1).sum(1), bad), "valid": int(good[m].sum()),
                          "still_valid": share((v0 * v1).sum(1), good), "higher": share((v0 * (r1 > r0)).sum(1), good),
                          "lower": share((v0 * (r1 < r0)).sum(1), good)})

        def complete_first(k: int, best: np.ndarray) -> dict:
            has = m & (count >= k)
            kept_k = (kept[:, :, k] * complete).sum(1) / np.maximum(count, 1)
            return {"problems": int(has.sum()),
                    **{name: fig(boot.ratio(np.where(has, x, 0.0), has.astype(float)))
                       for name, x in (("returned", kept_k), ("best_first", best), ("difference", kept_k - best))}}

        against = [{"turn": k, "returned": returns[k], "best_first": mean(pick[0]),
                    "difference": mean(kept[:, :, k].mean(1) - pick[0]),
                    "returned_valid": mean(kept_valid[:, :, k].mean(1)), "best_first_valid": mean(pick[1]),
                    "complete_first": complete_first(k, best)}
                   for k, pick, best in zip(ks, alone, alike)]
        readings = [{"turn": t, **{k: fig(boot.ratio(np.where(m, sums[k][:, t], 0.0), np.where(m, ns[k][:, t], 0.0)),
                                          ns[k][m, t].sum()) for k in READINGS}}
                    for t in range(1, shape[2])]
        sequels = [{"before": f, **{o: fig(boot.ratio(np.where(m, follows[f][:, j], 0.0),
                                                      np.where(m, follows[f].sum(1), 0.0)), follows[f][m].sum())
                                    for j, o in enumerate(OUTCOMES)}}
                   for f in FAILURES]
        return {"problems": int(m.sum()), "turns": per_turn, "after": after, "against": against,
                "readings": readings, "follows": sequels}

    masks = {"all": np.ones(len(ids), bool), "training": role == "training", "selection": role == "selection",
             **{f: fam == f for f in sorted(set(fam))}}
    return {"boot": b, "roles": dict(zip(fam, role)), "scopes": {k: scope(m) for k, m in masks.items()}}


def _f(x: dict, digits: int = 3) -> str:
    """A figure as `value [low, high]`."""
    def num(v):
        return "nan" if v is None else f"{v:.{digits}f}"
    return f"{num(x['value'])} [{num(x['ci'][0])}, {num(x['ci'][1])}]"


def _v(x: dict) -> str:
    return "  nan" if x["value"] is None else f"{x['value']:5.2f}"


def report(settings: dict, fg: dict) -> str:
    s, sc, w = settings, fg["scopes"], 22
    lines = [f"Refinement of {s['run']}, adapter {s['adapter']} in the evaluation {s['tag']}: {sc['all']['problems']} "
             f"fixed problems x {s['episodes']} episodes x {s['turns']} turns, {problems.PRACTICE} practice instances, "
             f"answers up to {s['max_tokens']} tokens. Every episode starts from its family's trivial program, turn 0.",
             f"System sentence: {s['system']}",
             "Means over problems of a problem's mean over its episodes; in brackets the 95% interval of a bootstrap "
             f"over problems within families ({fg['boot']} draws).", ""]

    def table(title: str, part: str, header: str, row) -> None:
        lines.extend([title, f"{'scope':<10} {'turn':>4}  {header}"])
        lines.extend(f"{name:<10} {t['turn']:>4}  {row(t)}" for name in SCOPES for t in sc[name][part])
        lines.append("")

    table("1. The turn's program: valid share and mean reward on the hidden instances, mean practice score", "turns",
          f"{'valid':<{w}}  {'reward':<{w}}  practice",
          lambda t: f"{_f(t['valid']):<{w}}  {_f(t['reward']):<{w}}  {_f(t['practice'])}")
    table("2. The program that counts if the episode stops after the turn (best practice score so far, the earliest on "
          "ties): hidden reward, gain over the given program", "turns", f"{'returned':<{w}}  gain",
          lambda t: f"{_f(t['returned']):<{w}}  {_f(t['gain'])}")
    table("3. The next turn after a program that is not valid (share valid next) and after a valid one (shares still "
          "valid, higher and lower in hidden reward)", "after",
          f"{'not valid':>9}  {'valid next':<{w}}  {'valid':>5}  {'still valid':<{w}}  {'higher':<{w}}  lower",
          lambda t: f"{t['not_valid']:>9}  {_f(t['valid_next']):<{w}}  {t['valid']:>5}  {_f(t['still_valid']):<{w}}  "
                    f"{_f(t['higher']):<{w}}  {_f(t['lower'])}")
    table("4. The returned program's hidden reward across a problem's episodes: standard deviation, best minus mean",
          "turns", f"{'sd':<{w}}  best - mean", lambda t: f"{_f(t['sd']):<{w}}  {_f(t['best_minus_mean'])}")
    table("5. The answers: mean tokens, share cut off at the token limit", "turns", f"{'tokens':<{w}}  cut off",
          lambda t: f"{_f(t['tokens'], 0):<{w}}  {_f(t['cut_off'])}")
    table("6. Feedback against independent attempts: after k turns (the turn column) the program that counts, against "
          "the program that counts by the same rule among the given program and the first attempts of k distinct "
          "episodes on their practice scores (mean over the ordered choices): hidden rewards, their difference, valid "
          "shares", "against",
          f"{'returned':<{w}}  {'best first':<{w}}  {'difference':<{w}}  {'valid returned':<{w}}  valid best first",
          lambda t: f"{_f(t['returned']):<{w}}  {_f(t['best_first']):<{w}}  {_f(t['difference']):<{w}}  "
                    f"{_f(t['returned_valid']):<{w}}  {_f(t['best_first_valid'])}")
    table("7. The same with like against like: only the episodes whose first answer was not cut off at the token "
          "limit, against the best of the first attempts of k such episodes, over the problems that have k of them",
          "against", f"{'problems':>8}  {'returned':<{w}}  {'best first':<{w}}  difference",
          lambda t: f"{t['complete_first']['problems']:>8}  {_f(t['complete_first']['returned']):<{w}}  "
                    f"{_f(t['complete_first']['best_first']):<{w}}  {_f(t['complete_first']['difference'])}")

    table("8. Revisions: by turn the mean of each reading over the answers it applies to, their number after it. Gain: "
          "of a running answer, its hidden score less that of the program that counted before it. Kept: of an answer "
          "with a program, the share of the last program's lines it keeps. On counting: when the program that counts "
          "is not the last one, 1 if the answer keeps more of the program that counts, 0 if less, 1/2 if as much. "
          "Recovers: after a failed answer (crash, late, invalid, no program), 1 if it runs. Time: of a running "
          "answer, its share of the CPU time limit", "readings",
          "  ".join(f"{k:<{w + 6}}" for k in READINGS),
          lambda t: "  ".join(f"{_f(t[k]) + ' ' + str(t[k]['n']):<{w + 6}}" for k in READINGS))
    lines += ["9. What follows a failed answer: by its outcome at turns 1 to "
              f"{len(sc['all']['turns']) - 2}, the share of the next answer's outcomes (estimates only, figures.json "
              "has their intervals), over this many answers",
              f"{'scope':<10} {'before':<10} {'answers':>7}  " + " ".join(f"{o:>{max(6, len(o))}s}" for o in OUTCOMES)]
    lines.extend(f"{name:<10} {x['before']:<10} {x['ok']['n']:>7}  "
                 + " ".join(f"{_v(x[o]):>{max(6, len(o))}s}" for o in OUTCOMES) for name in SCOPES
                 for x in sc[name]["follows"])
    lines.append("")

    def group(figs) -> str:
        return " ".join(_v(x) for x in figs)

    g = 6 * len(sc["all"]["turns"])  # a group of figures by turn and the space after it
    lines.append("Families, estimates only (figures.json has their intervals): by turn the valid share, the mean "
                 "reward and the returned program's reward; after each turn but the last the share valid next")
    lines.append(f"{'family':<24}{'role':<11}" + "".join(f"{h:<{g}}" for h in ("valid", "reward", "returned"))
                 + "valid next")
    for name, role in fg["roles"].items():
        f = sc[name]
        lines.append(f"{name:<24}{role or '-':<11}" + "".join(f"{group(t[k] for t in f['turns']):<{g}}"
                                                       for k in ("valid", "reward", "returned"))
                     + group(t["valid_next"] for t in f["after"]))
    return "\n".join(lines) + "\n"


def read(run_dir: Path, tag: str, adapter: str) -> tuple[dict, list[dict]]:
    """(settings, records) of one adapter's episodes in a complete evaluation: the evaluation's settings that the
    report names, and every turn of the adapter's episodes."""
    if tag == evaluate.BLIND_TAG:
        raise SystemExit(f"the tag {tag} is the blind evaluation's, which evotaste.harvest alone reads")
    summary, records = evaluate.read(run_dir, tag)
    if adapter not in summary["adapters"]:
        raise SystemExit(f"the evaluation {tag} has no adapter {adapter} (it has {sorted(summary['adapters'])})")
    e = summary["episode"]
    settings = {"run": summary["run"], "tag": tag, "adapter": adapter,
                "adapter_sha256": summary["adapters"][adapter]["adapter_sha256"], "episodes": summary["episodes"],
                "turns": e["turns"], "max_tokens": e["max_tokens"], "system": e["system"]}
    return settings, [r for r in records if r["adapter"] == adapter]


def write_report(run_dir: Path, tag: str, adapter: str) -> str:
    settings, records = read(run_dir, tag, adapter)
    fg = figures(settings, records, BOOT)
    out = paths.results() / settings["run"] / "refine" / tag / adapter
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.json").write_text(json.dumps({"settings": settings, **fg}, indent=1))
    text = report(settings, fg)
    (out / "report.txt").write_text(text)
    return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report", help="the report on one adapter's episodes in an evaluation")
    p.add_argument("run_dir", type=paths.run, metavar="run")
    p.add_argument("--tag", required=True, help="the evaluation's tag")
    p.add_argument("--adapter", default="base", help="the label of the adapter in the evaluation")
    args = ap.parse_args(argv)
    print(write_report(args.run_dir, args.tag, args.adapter), end="")


if __name__ == "__main__":
    main()
