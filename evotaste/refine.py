"""The refinement census: can a model improve its program from what the sandbox says about it? No training.

  python -m evotaste.refine run runs/<name> --turns 4 --episodes 8 --tag T [--adapter base] [--seeded] [--system S]
      [--max-tokens N]
  python -m evotaste.refine report runs/<name> --tag T

An episode is one conversation about one of the run's probe problems. Turn 1 is an ordinary attempt: the prompt, the
sampling settings and the token limit of a probe. After each turn the turn's program is run in the sandbox on PRACTICE
practice instances, and the next user message (`feedback`, worded by FEEDBACK) gives the score's scale and what came
of the program on each instance: a valid answer's score, objective value, the instance's trivial and reference values
and the CPU time against the limit, or what went wrong. It says which program is the best so far by the rule that
picks the returned one, and that this is the one that counts, and asks for an improved complete program; the
conversation keeps its whole history. A problem's practice instances are of its setting, built
as its hidden instances are, with the same limits, from seeds of the problem's id, the word "practice" and their index:
every episode of a problem sees the same ones, and they are none of its hidden instances and none of the training
stream's. Every turn's program is also scored on the problem's hidden instances exactly as an ordinary attempt is; that
is recorded for analysis and never shown to the model. An episode returns the turn with the best mean practice score,
the latest on ties, or its first turn when no turn has a valid practice result (`returned`).

A seeded census (`--seeded`) starts every episode from its family's trivial program, which is valid and scores 0.3 by
construction, so that everything above that floor is the model's improvement. The program is turn 0: it is scored as
a turn's program is, on the hidden and the practice instances, and the first user message is the question followed by
GIVEN's introduction, the program in a fenced block and its feedback. It takes part in the returned rule like any
turn, and the model then has its turns 1 to `turns`.

`--system S` gives every episode the system sentence S in place of prompts.SYSTEM_PROMPT, to measure what another
instruction on the form of the answer does to its length and its quality.

A census is a stage (evotaste.stages) in runs/<name>/refine/<tag>/: its jobs are the (problem, episode) pairs, made
CHUNK at a time through all their turns, so a killed census loses the chunks in flight and the same command resumes
it. A record is one turn of one episode: the answer and its scoring on the hidden instances as `member.attempt_records`
gives them, with the episode, the turn, the prompt's length, the scoring on the practice instances, the feedback it
brought and the turn the episode would return if it stopped there. The practice problems are kept beside the records
(practice.jsonl.gz). The server's context is CONTEXT tokens, and a prompt that leaves less than the token limit for the
answer stops the census.

The report reads a complete census and writes report.txt and figures.json to results/<name>/refine/<tag>/. A gain
over turn 1 can be nothing but picking among more attempts, since the program returned after k turns is the best of k
by practice score. So the report sets it against the same choice without feedback: the best of the first attempts of k
distinct episodes of the problem by `returned` on their practice scores, averaged over the ordered choices
(`best_first`), for k up to the number of episodes. A first answer that was cut off at the token limit has no program,
and first answers are cut off more often than later ones, so the report gives the comparison a second time with like
against like: only the episodes whose first answer was complete, on both sides.

The probe problems hold no blind family, and building or scoring one is refused (open_tasks.family, harness.evaluate).
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import re
from pathlib import Path

import numpy as np

from evotaste import stages
from evotaste.cli import logged, revision, server_options, server_overrides, setup_logging
from evotaste.evaluate import resolve_adapter
from evotaste.member import Run, attempt_records
from evotaste.method.stats import SEED, Boot, fig
from evotaste.open_tasks import family, harness, problems
from evotaste.open_tasks.core import program_text
from evotaste.open_tasks.harness import SCORING
from evotaste.prompts import SYSTEM_PROMPT
from evotaste.records import read_json, read_jsonl_gz, write_jsonl_gz
from evotaste.sampler import Request, Sample, serving
from evotaste.seeds import stable_seed
from evotaste.trainer import adapter_sha256
from evotaste.worker import run_server

log = logging.getLogger("evotaste.refine")
PRACTICE = 2  # practice instances per problem
CHUNK = 64  # episodes per chunk: the unit of resumption
CONTEXT = 32768  # the server's context; four turns of answers at the 4,096-token limit need about 17,500
BOOT = 1000  # bootstrap draws of the report
SCOPES = ("all", "training", "selection")
# The user message after a turn: the opening and the score's scale, whether the program was reproducible, one line per
# practice instance, which program is the best so far, the request; or, when no program ran, the reason instead of
# the opening and the lines. The scale is core.score's: TRIVIAL_SCORE at the anchor t, 1 at the anchor r or better,
# logarithmic in the gap to r between them (linear below the family's resolution), FLOOR for the least valid answer.
FEEDBACK = {
    "opening": "Your program was run on {n} practice instances like the hidden ones.",
    "scale": "A valid answer scores 0.3 when its objective value is that of a trivial valid answer and 1 when it "
             "reaches the reference value, which is a known optimum or the best a strong program found. Each line "
             "gives your value with those two.",
    "nondeterministic": "Two runs of your program on practice instance 1 gave different results, so it is not "
                        "reproducible and every instance scores 0.",
    "line": "- practice instance {i}: {outcome}",
    "ok": "score {score:.2f}, objective value {value} (trivial {trivial}, reference {reference}), CPU time {cpu:.2f} s "
          "of {limit:g} s",
    "crash": "crashed: {error}",
    "where": "{error}, at line {n} of your program: `{code}`",
    "invalid": "invalid answer: {error}",
    "late": "stopped at the limit of {limit:g} s of CPU time",
    "blocked": "stopped: it {error}",
    "cut off": "Your answer was cut off at the token limit of {max_tokens} tokens, so its program was not run.",
    "no program": "Your answer held no complete fenced Python code block, so no program was run.",
    "best": "The program of your answer {turn} is the best so far, with a mean practice score of {score:.2f}.",
    "this best": "This program is the best so far, with a mean practice score of {score:.2f}.",
    "counts": "The program with the best mean practice score is the one that counts at the end.",
    "ask": "Give a complete improved program in the same form as before.",
}
# A seeded episode's texts: what introduces the program it is given, the opening of that program's feedback, and the
# best-so-far line while that program is the best.
GIVEN = {
    "intro": "Here is a valid program that does next to nothing to optimise the objective, given only as a starting "
             "point and not as a suggested method.",
    "opening": "It was run on {n} practice instances like the hidden ones.",
    "best": "The program you were given is the best so far, with a mean practice score of {score:.2f}.",
}
_LINE = re.compile(r"\(solution\.py, line (\d+)\)")  # where a syntax error is, in the harness's error text


def _number(v: float) -> str:
    """An objective value in the feedback: whole from 100,000 up, else six significant digits."""
    return f"{v:.0f}" if abs(v) >= 1e5 else f"{v:.6g}"


def feedback(status: str, program: str | None, practice: dict, problem: dict, scores: list[float],
             max_tokens: int, first: int = 1) -> str:
    """The user message after a turn whose answer had the outcome `status` on the hidden instances and whose `program`
    scored `practice` (as harness.evaluate scores it) on the practice problem `problem`; `scores` are the mean
    practice scores of the turns so far, this one last, from turn `first` (0 in a seeded episode: its given program,
    which turn 0 is about). Per instance: the score of a valid answer with its objective value, the instance's anchors
    and the CPU time against the limit; or what went wrong in the harness's words (the last line of a crash's error,
    with the line of the program a syntax error names). The harness keeps no traceback, so no other crash names a
    line. Then the best program so far by `returned`, once some turn has a valid practice result."""
    turn = first + len(scores) - 1
    if status in ("cut off", "no program"):
        lines = [FEEDBACK[status].format(max_tokens=max_tokens)]
    else:
        limit, code = problem["time_limit_s"], (program or "").split("\n")
        opening = (GIVEN if turn == 0 else FEEDBACK)["opening"]
        lines = [f"{opening.format(n=len(practice['instances']))} {FEEDBACK['scale']}"]
        if not practice["reproducible"]:
            lines.append(FEEDBACK["nondeterministic"])
        for i, (x, (t, r)) in enumerate(zip(practice["instances"], problem["anchors"]), 1):
            error = (x["error"] or "").strip().rpartition("\n")[2]
            kind = "blocked" if x["status"] == "late" and not error.startswith("used") else x["status"]
            n = int(m[1]) if x["status"] == "crash" and (m := _LINE.search(error)) else 0
            if 0 < n <= len(code) and code[n - 1].strip():
                error = FEEDBACK["where"].format(error=error, n=n, code=code[n - 1].strip())
            values = {} if x["value"] is None else {"value": _number(x["value"]), "trivial": _number(t),
                                                    "reference": _number(r)}
            lines.append(FEEDBACK["line"].format(i=i, outcome=FEEDBACK[kind].format(
                score=x["score"], cpu=x["cpu_s"], limit=limit, error=error, **values)))
    best = returned(scores, first)
    if scores[best - first] > 0:
        said = GIVEN["best"] if best == 0 else FEEDBACK["this best"] if best == turn else FEEDBACK["best"]
        lines.append(f"{said.format(turn=best, score=scores[best - first])} {FEEDBACK['counts']}")
    return "\n".join([*lines, FEEDBACK["ask"]])


def returned(practice_rewards: list[float], first: int = 1) -> int:
    """The turn an episode returns after turns (numbered from `first`) with these mean practice scores: the best, the
    latest on ties; the first turn when none is above 0 (no valid practice result: a valid answer scores at least
    0.01)."""
    best = max(practice_rewards)
    return first if best <= 0 else max(t for t, r in enumerate(practice_rewards, first) if r == best)


def given(problem: dict) -> str:
    """What a seeded episode is given after its question, as the text of its turn 0: GIVEN's introduction and the
    problem's family's trivial program in a fenced block."""
    return f"{GIVEN['intro']}\n\n```python\n{program_text(family(problem['family']), 'trivial').rstrip()}\n```"


def practice_problems(probed: list[dict]) -> list[dict]:
    """Per problem, its practice problem: the problem with PRACTICE instances of its setting in place of the hidden
    ones, built as those are (problems.build_problem) from seeds of its id, "practice" and the instance's index."""
    jobs = [(p["id"], p["family"], p["setting"], p["params"], "practice", (p["id"],)) for p in probed]
    return [{**q, "instances": q["instances"][:PRACTICE], "anchors": q["anchors"][:PRACTICE]}
            for q in problems.build(jobs)]


def conversation(tokenizer, messages: list[dict]) -> list[int]:
    """The prompt ids of a conversation so far, through the chat template as prompts.prompt_ids renders a question."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tokenizer(text, add_special_tokens=False).input_ids


def episode_records(run: Run, sampler, model: str, sha: str | None, jobs: list[tuple[dict, int]], practice: dict,
                    turns: int, seeded: bool = False, system: str = SYSTEM_PROMPT,
                    limit: int | None = None) -> list[dict]:
    """The records of the episodes `jobs` ((problem, episode) pairs), turn by turn and each turn of all of them at
    once: generate, score on the hidden and on the practice instances, answer with the feedback. A seeded episode's
    turn 0 is its given program (`given`) in place of a generated answer, and its text and feedback follow the
    question in the first user message; its record has no prompt and no tokens. An answer has up to `limit` tokens,
    a probe's limit if none is given."""
    limit, first = limit or run.cfg.probes.max_tokens, 0 if seeded else 1
    messages = [[{"role": "system", "content": system}, {"role": "user", "content": p["question"]}]
                for p, _ in jobs]
    out = [[] for _ in jobs]
    for t in range(first, turns + 1):
        if t == 0:
            prompts, samples = [None] * len(jobs), [[Sample(given(p), [], "stop", [])] for p, _ in jobs]
        else:
            prompts = [run.prompt(p["question"]) if (t, seeded, system) == (1, False, SYSTEM_PROMPT)
                       else conversation(run.tokenizer, m)
                       for (p, _), m in zip(jobs, messages)]
            for (p, e), ids in zip(jobs, prompts):
                if len(ids) + limit > CONTEXT:
                    raise RuntimeError(f"{p['id']} episode {e} turn {t}: a prompt of {len(ids)} tokens leaves less "
                                       f"than the {limit} answer tokens in the context of {CONTEXT}")
            samples = sampler.generate([Request(model, ids, 1, limit,
                                                stable_seed("refine", sha or "base", p["id"], e, t))
                                        for (p, e), ids in zip(jobs, prompts)])
        hidden = attempt_records([(p, g[0]) for (p, _), g in zip(jobs, samples)])
        practised = harness.evaluate([(family(p["family"]), practice[p["id"]], h["program"])
                                      for (p, _), h in zip(jobs, hidden)])
        for k, ((p, e), ids, h, q) in enumerate(zip(jobs, prompts, hidden, practised)):
            scores = [r["practice"]["reward"] for r in out[k]] + [q["reward"]]
            told = feedback(h["status"], h["program"], q, practice[p["id"]], scores, limit, first)
            out[k].append({**h, "episode": e, "turn": t, "prompt_tokens": None if ids is None else len(ids),
                           "practice": q, "feedback": told, "returned": returned(scores, first)})
            if t == 0:
                messages[k][1]["content"] += f"\n\n{h['text']}\n\n{told}"
            else:
                messages[k] += [{"role": "assistant", "content": h["text"]}, {"role": "user", "content": told}]
    return [r for rs in out for r in rs]


def stage_dir(run_dir: Path, tag: str) -> Path:
    return Path(run_dir) / "refine" / tag


def census(run: Run, out: Path, label: str, turns: int, episodes: int, overrides: dict, seeded: bool = False,
           system: str | None = None, max_tokens: int | None = None) -> None:
    """The census stage `out`: `episodes` episodes of `turns` turns of the adapter `label` (evaluate's labels: base,
    <member>, <member>@<step>) at every probe problem of the run, each from the family's trivial program if
    `seeded` and under the system sentence `system` if one is given (each recorded in the settings only then, so that
    a census made before the option reads as it did), with answers of up to `max_tokens` tokens in place of a probe's
    limit if that is given."""
    if turns < 1 or episodes < 1 or (max_tokens is not None and max_tokens < 1):
        raise SystemExit("turns, episodes and the token limit must be at least 1")
    limit = max_tokens or run.cfg.probes.max_tokens
    path = resolve_adapter(run, label)
    sha = None if path is None else adapter_sha256(path)
    probed = list(run.probed)
    settings = {"run": run.cfg.name, "problems_sha256": stages.sha256_file(problems.fixed_path(run.dir)),
                "probe_sha256": stages.sha256_file(problems.probe_path(run.dir)), "scoring": SCORING,
                "adapter": label, "adapter_sha256": sha, "turns": turns, "episodes": episodes, "practice": PRACTICE,
                "max_tokens": limit, "context": CONTEXT, "feedback": FEEDBACK,
                **({"seeded": True, "given": GIVEN} if seeded else {}), **({"system": system} if system else {})}
    jobs = [(p, e) for p in probed for e in range(episodes)]
    stages.open_stage(out, settings, len(jobs), CHUNK)
    todo = stages.todo(out)
    log.info("%s: %d problems x %d episodes x %d turns of %s%s in %d-episode chunks: %d chunks to do, revision %s",
             out, len(probed), episodes, turns, label, " from the trivial program" if seeded else "", CHUNK,
             len(todo), revision(run.cfg.name))
    if not todo:
        return
    if not (out / "practice.jsonl.gz").exists():
        log.info("building the practice instances of %d problems", len(probed))
        write_jsonl_gz(out / "practice.jsonl.gz", practice_problems(probed))
    practice = {q["id"]: q for q in read_jsonl_gz(out / "practice.jsonl.gz")}
    server = run_server(run, overrides, f"refine-{out.name}")
    server.max_model_len = CONTEXT
    with serving(server, run.cfg.name) as sampler:
        model = run.cfg.profile.path if path is None else sampler.load_existing(label, path)

        def make(c: int) -> list[dict]:  # the whole chunk, in run_chunks' generating threads: two chunks in flight
            return episode_records(run, sampler, model, sha, [jobs[i] for i in stages.jobs_of(out, c)], practice,
                                   turns, seeded, system or SYSTEM_PROMPT, limit)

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


def best_first(practice: np.ndarray, reward: np.ndarray, valid: np.ndarray, k: int, given: bool = False,
               among: np.ndarray | None = None) -> np.ndarray:
    """Per problem (a row of the arrays, a column per episode, of first attempts): the hidden reward and the valid
    share of the attempt `returned` picks from the first attempts of k distinct episodes by their practice scores, in
    the order chosen, averaged over the ordered choices. Rows 0 and 1 of the result. If `given`, column 0 is a seeded
    census's given program and the attempts are the other columns: it takes part in every choice, ahead of them as
    turn 0 is. If `among` is given (shaped like the arrays), only the attempts it marks are chosen from, and a problem
    with fewer than k of them gets nan."""
    out = np.full((2, len(practice)), np.nan)
    lead = (0,) if given else ()
    for i, scores in enumerate(practice.tolist()):
        attempts = [j for j in range(len(lead), len(scores)) if among is None or among[i, j]]
        if len(attempts) < k:
            continue
        picks = [order[returned([scores[j] for j in order]) - 1]
                 for order in (lead + o for o in itertools.permutations(attempts, k))]
        out[:, i] = reward[i, picks].mean(), valid[i, picks].mean()
    return out


def figures(settings: dict, records: list[dict], b: int) -> dict:
    """Per scope (all problems, a role, a family) and turn: the valid share and mean reward of the turn's programs on
    the hidden instances and their mean practice score; the hidden reward of the program the episode returns if it
    stops there, its gain over the first turn (1, or 0 in a seeded census: the given program), its spread across a
    problem's episodes (sample standard deviation, best minus mean); the answers' tokens and share cut off. Per turn
    but the last: what the next turn makes of a program that is not valid and of one that is. Per k up to the episodes
    and the turns: the returned program after k turns against the best of k first attempts (`best_first`, which in a
    seeded census chooses among the given program too), in hidden reward, their difference and valid shares; and the
    same with like against like (`complete_first`): only the episodes whose first answer was not cut off, on both
    sides, over the problems that have k of them. A first answer is cut off more often than a later one, and a cut-off
    answer has no program, so without this the first attempts carry a handicap the later turns do not. Means over
    problems of a problem's mean over its episodes, with the bootstrap over problems within families."""
    meta = {r["problem"]: (r["family"], r["role"]) for r in records}
    ids = sorted(meta)
    row = {u: k for k, u in enumerate(ids)}
    fam, role = (np.array([meta[u][i] for u in ids], dtype=object) for i in (0, 1))
    boot = Boot(fam, b, SEED)
    first = 0 if settings.get("seeded") else 1
    shape = (len(ids), settings["episodes"], settings["turns"] + 1 - first)
    a = {k: np.zeros(shape) for k in ("reward", "valid", "practice", "returned", "tokens", "cut")}
    for r in records:
        i = (row[r["problem"]], r["episode"], r["turn"] - first)
        for k, v in (("reward", r["reward"]), ("valid", r["valid"]), ("practice", r["practice"]["reward"]),
                     ("returned", r["returned"]), ("tokens", r["completion_tokens"]),
                     ("cut", r["finish_reason"] != "stop")):
            a[k][i] = v
    kept, kept_valid = (np.take_along_axis(a[k], a["returned"].astype(int) - first, axis=2)
                        for k in ("reward", "valid"))
    # the first attempts, after the given program of episode 0 in a seeded census (every episode is given the same)
    columns = [a[k][:, :, 0] if first else np.concatenate([a[k][:, :1, 0], a[k][:, :, 1]], axis=1)
               for k in ("practice", "reward", "valid")]
    ks = range(1, min(settings["episodes"], settings["turns"]) + 1)
    alone = [best_first(*columns, k, not first) for k in ks]
    complete = a["cut"][:, :, 1 - first] == 0  # by problem and episode: the first answer was not cut off
    count = complete.sum(1)
    among = complete if first else np.concatenate([np.ones((len(ids), 1), bool), complete], axis=1)
    alike = [np.nan_to_num(best_first(*columns, k, not first, among)[0]) for k in ks]

    def scope(m: np.ndarray) -> dict:
        def mean(x):  # x: per problem
            return fig(boot.ratio(np.where(m, x, 0.0), m.astype(float)))

        def share(num, den):
            return fig(boot.ratio(np.where(m, num, 0.0), np.where(m, den, 0.0)))

        returns = [mean(kept[:, :, t].mean(1)) for t in range(shape[2])]
        per_turn = [{"turn": t + first, **{k: mean(a[k][:, :, t].mean(1)) for k in ("valid", "reward", "practice")},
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
            after.append({"turn": t + first, "not_valid": int(bad[m].sum()),
                          "valid_next": share(((1 - v0) * v1).sum(1), bad), "valid": int(good[m].sum()),
                          "still_valid": share((v0 * v1).sum(1), good), "higher": share((v0 * (r1 > r0)).sum(1), good),
                          "lower": share((v0 * (r1 < r0)).sum(1), good)})
        def complete_first(k: int, best: np.ndarray) -> dict:
            has = m & (count >= k)
            kept_k = (kept[:, :, k - first] * complete).sum(1) / np.maximum(count, 1)
            return {"problems": int(has.sum()),
                    **{name: fig(boot.ratio(np.where(has, x, 0.0), has.astype(float)))
                       for name, x in (("returned", kept_k), ("best_first", best), ("difference", kept_k - best))}}

        against = [{"turn": k, "returned": returns[k - first], "best_first": mean(pick[0]),
                    "difference": mean(kept[:, :, k - first].mean(1) - pick[0]),
                    "returned_valid": mean(kept_valid[:, :, k - first].mean(1)), "best_first_valid": mean(pick[1]),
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
    first = 0 if s.get("seeded") else 1
    seeded = " Every episode starts from its family's trivial program, turn 0." if s.get("seeded") else ""
    lines = [f"Refinement census of {s['run']}, adapter {s['adapter']}: {sc['all']['problems']} probe problems x "
             f"{s['episodes']} episodes x {s['turns']} turns, {s['practice']} practice instances, answers up to "
             f"{s['max_tokens']} tokens.{seeded}", *([f"System sentence: {s['system']}"] if s.get("system") else []),
             "Means over problems of a problem's mean over its episodes; in brackets the 95% interval of a bootstrap "
             f"over problems within families ({fg['boot']} draws).", ""]

    def table(title: str, part: str, header: str, row) -> None:
        lines.extend([title, f"{'scope':<10} {'turn':>4}  {header}"])
        lines.extend(f"{name:<10} {t['turn']:>4}  {row(t)}" for name in SCOPES for t in sc[name][part])
        lines.append("")

    table("1. The turn's program: valid share and mean reward on the hidden instances, mean practice score", "turns",
          f"{'valid':<{w}}  {'reward':<{w}}  practice",
          lambda t: f"{_f(t['valid']):<{w}}  {_f(t['reward']):<{w}}  {_f(t['practice'])}")
    table("2. The program the episode returns if it stops after the turn (best practice score so far): hidden reward, "
          f"gain over turn {first}", "turns", f"{'returned':<{w}}  gain",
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
    table("6. Feedback against independent attempts: after k turns (the turn column) the returned program, against the "
          "best of the first attempts of k distinct episodes by the same rule on their practice scores (mean over the "
          f"ordered choices){', both choosing among the given program too' if not first else ''}: hidden rewards, "
          "their difference, valid shares", "against",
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
    out = Path("results") / settings["run"] / "refine" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures.json").write_text(json.dumps({"settings": settings, **fg}, indent=1))
    text = report(settings, fg)
    (out / "report.txt").write_text(text)
    return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("run_dir", type=Path)
    r.add_argument("--turns", type=int, required=True)
    r.add_argument("--episodes", type=int, required=True)
    r.add_argument("--tag", required=True, help="output subdirectory of runs/<name>/refine/")
    r.add_argument("--adapter", default="base", help="base, <member> (its last kept adapter) or <member>@<step>")
    r.add_argument("--seeded", action="store_true", help="start every episode from the family's trivial program")
    r.add_argument("--system", help="the system sentence of every episode, in place of prompts.SYSTEM_PROMPT")
    r.add_argument("--max-tokens", type=int, help="the token limit of an answer, in place of the run's probe limit")
    server_options(r)
    p = sub.add_parser("report")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--tag", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        setup_logging(args.run_dir.name, f"refine-{args.tag}")
        logged(lambda: census(Run(args.run_dir), stage_dir(args.run_dir, args.tag), args.adapter, args.turns,
                              args.episodes, server_overrides(args), args.seeded, args.system, args.max_tokens))
    else:
        print(write_report(args.run_dir, args.tag), end="")


if __name__ == "__main__":
    main()
