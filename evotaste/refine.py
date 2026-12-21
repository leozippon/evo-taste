"""The refinement census: can a model improve its program from what the sandbox says about it? No training.

  python -m evotaste.refine run <name> --turns 4 --episodes 8 --tag T [--adapter base] [--system S]
      [--max-tokens N]
  python -m evotaste.refine report <name> --tag T

A census plays `episodes` episodes (evotaste.episode) of `turns` turns of one adapter at every probe problem of the
run, each from its family's trivial program, under the system sentence S (prompts.SYSTEM_PROMPT unless given) with
answers of up to N tokens (a probe's limit unless given). An episode's seeds are stable_seed("episode", the adapter's
hash or "base", the problem's id, the episode, the turn).

A census is a stage (evotaste.stages) in runs/<name>/refine/<tag>/: its jobs are the (problem, episode) pairs, made
CHUNK at a time through all their turns, so a killed census loses the chunks in flight and the same command resumes
it. Its records are the episodes' (episode.play), every turn of them. The server's context is CONTEXT tokens.

The report reads a complete census and writes report.txt and figures.json to results/<name>/refine/<tag>/. A gain
over the given program can be nothing but picking among more attempts, since the program that counts after k turns is
the best of k and the given one by practice score. So the report sets it against the same choice without feedback:
the program that counts among the given one and the first attempts of k distinct episodes of the problem, by
`episode.counts` on their practice scores, averaged over the ordered choices (`best_first`), for k up to the number of
episodes. A first answer that was cut off at the token limit has no program, and first answers are cut off more often
than later ones, so the report gives the comparison a second time with like against like: only the episodes whose
first answer was complete, on both sides.

The probe problems hold no blind family, and building or scoring one is refused (open_tasks.family, harness.evaluate).
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import numpy as np

from evotaste import config, episode, paths, stages
from evotaste.cli import logged, revision, server_options, server_overrides, setup_logging
from evotaste.evaluate import resolve_adapter
from evotaste.member import Run
from evotaste.method.stats import SEED, Boot, fig
from evotaste.open_tasks import family, problems
from evotaste.open_tasks.harness import SCORING
from evotaste.prompts import SYSTEM_PROMPT
from evotaste.records import read_json
from evotaste.sampler import serving
from evotaste.seeds import stable_seed
from evotaste.trainer import adapter_sha256
from evotaste.worker import run_server

log = logging.getLogger("evotaste.refine")
CHUNK = 64  # episodes per chunk: the unit of resumption
CONTEXT = 32768  # the server's context: four turns of answers at the 6,144-token limit always fit
BOOT = 1000  # bootstrap draws of the report
SCOPES = ("all", "training", "selection")


def stage_dir(run_dir: Path, tag: str) -> Path:
    return Path(run_dir) / "refine" / tag


def census(run: Run, out: Path, label: str, turns: int, episodes: int, overrides: dict, system: str | None = None,
           max_tokens: int | None = None) -> None:
    """The census stage `out`: `episodes` episodes of `turns` turns of the adapter `label` (evaluate's labels: base,
    <member>, <member>@<step>) at every probe problem of the run."""
    if turns < 1 or episodes < 1 or (max_tokens is not None and max_tokens < 1):
        raise SystemExit("turns, episodes and the token limit must be at least 1")
    settings_ = config.Episode(turns, max_tokens or run.cfg.probes.max_tokens, CONTEXT, system or SYSTEM_PROMPT)
    path = resolve_adapter(run, label)
    sha = None if path is None else adapter_sha256(path)
    probed = list(run.probed)
    settings = {"run": run.cfg.name, "problems_sha256": stages.sha256_file(problems.fixed_path(run.dir)),
                "probe_sha256": stages.sha256_file(problems.probe_path(run.dir)), "scoring": SCORING,
                "adapter": label, "adapter_sha256": sha, "turns": turns, "episodes": episodes,
                "max_tokens": settings_.max_tokens, "context": CONTEXT, "system": settings_.system,
                "texts": episode.TEXTS}
    jobs = [(p, e) for p in probed for e in range(episodes)]
    for p in probed:
        family(p["family"])  # a blind family is refused before anything is served
    stages.open_stage(out, settings, len(jobs), CHUNK)
    todo = stages.todo(out)
    log.info("%s: %d problems x %d episodes x %d turns of %s in %d-episode chunks: %d chunks to do, revision %s", out,
             len(probed), episodes, turns, label, CHUNK, len(todo), revision(run.cfg.name))
    if not todo:
        return
    server = run_server(run, overrides, f"refine-{out.name}")
    server.max_model_len = CONTEXT
    with serving(server, run.cfg.name) as sampler:
        model = run.cfg.model if path is None else sampler.load_existing(label, path)

        def make(c: int) -> list[dict]:  # the whole chunk, in run_chunks' generating threads: two chunks in flight
            played = episode.play(run.tokenizer, sampler, model, [jobs[i] for i in stages.jobs_of(out, c)], settings_,
                                  lambda p, e, t: stable_seed("episode", sha or "base", p["id"], e, t))
            return [r for records, _ in played for r in records]

        stages.run_chunks(out, todo, make, lambda c, records: records)


def read(run_dir: Path, tag: str) -> tuple[dict, list[dict]]:
    """(settings, records) of a complete census made under the current scoring version."""
    out = stage_dir(run_dir, tag)
    if not (out / "manifest.json").exists():
        raise SystemExit(f"{out}: no census here")
    settings = read_json(out / "manifest.json")["settings"]
    if settings["scoring"] != SCORING:
        raise SystemExit(f"{out} was scored under scoring version {settings['scoring']}, this code is at {SCORING}")
    return settings, stages.read_stage(out, settings)


# ---------------------------------------------------------------------------------------------------------------
# report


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
    bootstrap over problems within families."""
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
        return {"problems": int(m.sum()), "turns": per_turn, "after": after, "against": against}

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
    lines = [f"Refinement census of {s['run']}, adapter {s['adapter']}: {sc['all']['problems']} probe problems x "
             f"{s['episodes']} episodes x {s['turns']} turns, {problems.PRACTICE} practice instances, answers up to "
             f"{s['max_tokens']} tokens. Every episode starts from its family's trivial program, turn 0.",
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

    def group(figs) -> str:
        return " ".join(_v(x) for x in figs)

    g = 6 * len(sc["all"]["turns"])  # a group of figures by turn and the space after it
    lines.append("Families, estimates only (figures.json has their intervals): by turn the valid share, the mean "
                 "reward and the returned program's reward; after each turn but the last the share valid next")
    lines.append(f"{'family':<24}{'role':<11}" + "".join(f"{h:<{g}}" for h in ("valid", "reward", "returned"))
                 + "valid next")
    for name, role in fg["roles"].items():
        f = sc[name]
        lines.append(f"{name:<24}{role:<11}" + "".join(f"{group(t[k] for t in f['turns']):<{g}}"
                                                       for k in ("valid", "reward", "returned"))
                     + group(t["valid_next"] for t in f["after"]))
    return "\n".join(lines) + "\n"


def write_report(run_dir: Path, tag: str) -> str:
    settings, records = read(run_dir, tag)
    fg = figures(settings, records, BOOT)
    out = paths.results() / settings["run"] / "refine" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.json").write_text(json.dumps({"settings": settings, **fg}, indent=1))
    text = report(settings, fg)
    (out / "report.txt").write_text(text)
    return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("run_dir", type=paths.run, metavar="run")
    r.add_argument("--turns", type=int, required=True)
    r.add_argument("--episodes", type=int, required=True)
    r.add_argument("--tag", required=True, help="output subdirectory of runs/<name>/refine/")
    r.add_argument("--adapter", default="base", help="base, <member> (its last kept adapter) or <member>@<step>")
    r.add_argument("--system", help="the system sentence of every episode, in place of prompts.SYSTEM_PROMPT")
    r.add_argument("--max-tokens", type=int, help="the token limit of an answer, in place of the run's probe limit")
    server_options(r)
    p = sub.add_parser("report")
    p.add_argument("run_dir", type=paths.run, metavar="run")
    p.add_argument("--tag", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        setup_logging(args.run_dir.name, f"refine-{args.tag}")
        logged(lambda: census(Run(args.run_dir), stage_dir(args.run_dir, args.tag), args.adapter, args.turns,
                              args.episodes, server_overrides(args), args.system, args.max_tokens))
    else:
        print(write_report(args.run_dir, args.tag), end="")


if __name__ == "__main__":
    main()
