"""Episodes: the one unit of work of training, probes, evaluation and the census.

An episode is one conversation about one problem. Its first user message is the problem's question, then the answer's
token limit and its family's trivial program (`given`, valid by construction and scoring TRIVIAL_SCORE) and that
program's feedback. The model then has `turns` turns, each answered with a complete program, and each answer is
followed by its feedback, so a turn's prompt is the whole conversation before it. An answer of up to `max_tokens` tokens that reaches the limit is cut off:
its program is not run and its turn is lost. A prompt that leaves the answer less than its limit in the server's
`context` stops the episode's caller. A feedback's every part has a fixed bound in bytes, and a token is at least a
byte, so four turns at the limit of 6,144 fit the context of 32,768 tokens by construction (as a test measures with
the 27B's tokenizer on every family's longest statement).

Feedback comes from the problem's practice instances (open_tasks.problems.build_problem: PRACTICE instances of the
problem's setting, from seeds of its id alone, so every episode of the problem sees the same ones and none of them is
hidden): the score's scale, then per instance the score of a valid answer with its objective value beside the
instance's trivial and reference values and the CPU time against the limit, or what went wrong (the error cut to
ERROR_BYTES, and the line of the program a crash arose at cut to LINE_BYTES), then which program counts so far, and the
request for an improved complete program (`feedback`). Every program is also scored on the hidden instances, which is
never shown. The words are the run's (config.Episode.texts): TEXTS as they were when the run was prepared.

Which program counts (`counts`): the given program, until a later turn's program has a strictly higher mean practice
score; on ties the earliest. The episode's reward is the hidden score of the program that counts after its last turn
(`returned`). A turn's credit is that reward less the hidden score of the program that counted before the turn
(`credit`): what the episode made of the program the turn was given to improve.

A record is one turn of one episode, turn 0 being the given program: the problem, its family and role, the episode and
the turn; the answer (text, prompt_tokens, completion_tokens, finish_reason, logprob; turn 0 has no prompt and no
tokens); the scoring on the hidden instances as harness.score_attempts gives it (program, status, valid, reward,
reproducible, instances, repeat, introspection); the same on the practice instances (`practice`, without the program
and its introspection); the feedback it brought, and `counts`, the turn whose program counts after it. Callers add
where the episode was played (a member's step and the problem's position, or the adapter of an evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass

from evotaste.open_tasks import family, roles
from evotaste.open_tasks.core import program_text
from evotaste.open_tasks.harness import score_attempts
from evotaste.sampler import Request, Sample

# The parts of a feedback that the program decides are cut to fixed lengths in UTF-8 bytes, so that a feedback has at
# most a fixed number of tokens whatever the program: an error's message, and a line of the program quoted
ERROR_BYTES = 300
LINE_BYTES = 160
# The words of every episode: what comes between the question and the given program (the answer's token limit and what
# the program is), and the user message after a program, by part. The scale is core.score's: TRIVIAL_SCORE at the
# anchor t, 1 at the anchor r or better, logarithmic in the gap to r between them (linear below the family's
# resolution), FLOOR for the least valid answer. A run freezes them into its config when it is prepared and plays every
# episode with that copy, so a change here reaches only runs prepared after it.
TEXTS = {
    "intro": "An answer may be at most {max_tokens} tokens long, reasoning included. A longer one is cut off and its "
             "program is not run.\n\nHere is a valid program that does next to nothing to optimise the objective, "
             "given only as a starting point and not as a suggested method.",
    "given opening": "It was run on {n} practice instances like the hidden ones.",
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
    "given counts": "The program you were given is the best so far, with a mean practice score of {score:.2f}.",
    "this counts": "This program is the best so far, with a mean practice score of {score:.2f}.",
    "counts": "The program of your answer {turn} is the best so far, with a mean practice score of {score:.2f}.",
    "rule": "The program with the best mean practice score, the earliest of any tied, is the one that counts at the "
            "end.",
    "ask": "Give a complete improved program in the same form as before.",
}
PRACTICE_KEYS = ("status", "valid", "reproducible", "reward", "instances", "repeat")


def given(problem: dict, settings) -> str:
    """What every episode is given after its question: the introduction of the episode's words (`settings`,
    config.Episode) and the problem's family's trivial program in a fenced block. It is the text of turn 0."""
    intro = settings.texts["intro"].format(max_tokens=settings.max_tokens)
    return f"{intro}\n\n```python\n{program_text(family(problem['family']), 'trivial').rstrip()}\n```"


def practice(problem: dict) -> dict:
    """The problem with its practice instances in place of its hidden ones."""
    return {**{k: v for k, v in problem.items() if k != "practice"}, **problem["practice"]}


def counts(scores: list[float]) -> int:
    """The turn whose program counts after turns 0, 1, .. with these mean practice scores: the given program (turn 0)
    until a later program scores strictly higher, so the earliest of the best."""
    return scores.index(max(scores))


def _number(v: float) -> str:
    """An objective value in the feedback: whole from 100,000 up, else six significant digits."""
    return f"{v:.0f}" if abs(v) >= 1e5 else f"{v:.6g}"


def _cut(text: str, n: int) -> str:
    """`text` cut to at most n bytes of UTF-8, at a character's boundary."""
    return text.encode()[:n].decode(errors="ignore")


def _outcome(x: dict, anchors: list[float], limit: float, code: list[str], texts: dict) -> str:
    """One practice instance's line: the score of a valid answer with its objective value, the anchors and the CPU
    time; or what went wrong in the harness's words (the last line of a crash's error, with the program's line it
    arose at when the harness could tell)."""
    error = _cut((x["error"] or "").strip().rpartition("\n")[2], ERROR_BYTES)
    kind = "blocked" if x["status"] == "late" and not error.startswith("used") else x["status"]
    n = x["line"] or 0
    if 0 < n <= len(code) and code[n - 1].strip():
        error = texts["where"].format(error=error, n=n, code=_cut(code[n - 1].strip(), LINE_BYTES))
    values = {} if x["value"] is None else {"value": _number(x["value"]), "trivial": _number(anchors[0]),
                                            "reference": _number(anchors[1])}
    return texts[kind].format(score=x["score"], cpu=x["cpu_s"], limit=limit, error=error, **values)


def feedback(scored: dict, program: str | None, problem: dict, scores: list[float], settings) -> str:
    """The user message after the program of turn len(scores) - 1 (0: the given program), which scored `scored` on the
    practice instances of `problem` (as harness.score_attempts scores them), in the episode's words (`settings`,
    config.Episode); `scores` are the mean practice scores of the turns so far, this one last."""
    texts, turn = settings.texts, len(scores) - 1
    if scored["status"] in ("cut off", "no program"):
        lines = [texts[scored["status"]].format(max_tokens=settings.max_tokens)]
    else:
        opening = texts["given opening" if turn == 0 else "opening"]
        lines = [f"{opening.format(n=len(scored['instances']))} {texts['scale']}"]
        if not scored["reproducible"]:
            lines.append(texts["nondeterministic"])
        code = (program or "").split("\n")
        lines += [texts["line"].format(i=i, outcome=_outcome(x, a, problem["time_limit_s"], code, texts))
                  for i, (x, a) in enumerate(zip(scored["instances"], problem["practice"]["anchors"]), 1)]
    c = counts(scores)
    said = texts["given counts"] if c == 0 else texts["this counts"] if c == turn else texts["counts"]
    return "\n".join([*lines, f"{said.format(turn=c, score=scores[c])} {texts['rule']}", texts["ask"]])


def conversation(tokenizer, messages: list[dict]) -> list[int]:
    """The prompt ids of a conversation so far, through the chat template with thinking disabled."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tokenizer(text, add_special_tokens=False).input_ids


@dataclass
class Turn:
    """What an answered turn leaves besides its record: the prompt ids sent to the server and the sample it gave."""
    prompt: list[int]
    sample: Sample


def _scored(pairs: list[tuple[dict, Sample]]) -> list[tuple[dict, dict]]:
    """Per (problem, sample), its scoring on the hidden and on the practice instances, all in one batch."""
    out = iter(score_attempts([(q, s.text, s.finish_reason) for p, s in pairs for q in (p, practice(p))]))
    return [(hidden, {k: v for k, v in next(out).items() if k in PRACTICE_KEYS}) for hidden in out]


def play(tokenizer, sampler, model: str, jobs: list[tuple[dict, int]], settings, seed) -> list[tuple[list[dict],
                                                                                                    list[Turn]]]:
    """The episodes `jobs` ((problem, episode) pairs) under `settings` (config.Episode: turns, max_tokens, context,
    system, texts), all of them turn by turn: generate every episode's turn at once (the request of episode e's turn t
    at problem p with seed(p, e, t)), score on the hidden and the practice instances, answer with the feedback. The given
    program is scored once per problem. Per job, its records (turn 0 first) and its answered turns."""
    unique = list({p["id"]: p for p, _ in jobs}.values())
    first = dict(zip((p["id"] for p in unique),
                     _scored([(p, Sample(given(p, settings), [], "stop", [])) for p in unique])))
    records, turns, messages = [], [[] for _ in jobs], []
    for p, e in jobs:
        hidden, prac = first[p["id"]]
        told = feedback(prac, hidden["program"], p, [prac["reward"]], settings)
        records.append([{"problem": p["id"], "family": p["family"], "role": roles().get(p["family"]),
                         "episode": e, "turn": 0, "text": given(p, settings), "prompt_tokens": None,
                         "completion_tokens": 0, "finish_reason": "stop", "logprob": 0.0, **hidden, "practice": prac,
                         "feedback": told, "counts": 0}])
        messages.append([{"role": "system", "content": settings.system},
                         {"role": "user", "content": f"{p['question']}\n\n{given(p, settings)}\n\n{told}"}])
    for t in range(1, settings.turns + 1):
        prompts = [conversation(tokenizer, m) for m in messages]
        for (p, e), ids in zip(jobs, prompts):
            if len(ids) + settings.max_tokens > settings.context:
                raise RuntimeError(f"{p['id']} episode {e} turn {t}: a prompt of {len(ids)} tokens leaves less than "
                                   f"the {settings.max_tokens} answer tokens in the context of {settings.context}")
        samples = [g[0] for g in sampler.generate([Request(model, ids, 1, settings.max_tokens, seed(p, e, t))
                                                   for (p, e), ids in zip(jobs, prompts)])]
        for k, ((p, e), ids, s, (hidden, prac)) in enumerate(zip(jobs, prompts, samples,
                                                                 _scored([(p, s) for (p, _), s in zip(jobs, samples)]))):
            scores = [r["practice"]["reward"] for r in records[k]] + [prac["reward"]]
            told = feedback(prac, hidden["program"], p, scores, settings)
            records[k].append({"problem": p["id"], "family": p["family"], "role": roles().get(p["family"]),
                               "episode": e, "turn": t, "text": s.text, "prompt_tokens": len(ids),
                               "completion_tokens": len(s.token_ids), "finish_reason": s.finish_reason,
                               "logprob": s.logprob, **hidden, "practice": prac, "feedback": told,
                               "counts": counts(scores)})
            turns[k].append(Turn(ids, s))
            messages[k] += [{"role": "assistant", "content": s.text}, {"role": "user", "content": told}]
    return list(zip(records, turns))


def credit(records: list[dict]) -> list[float | None]:
    """Per record of one episode (turn 0 first), the turn's credit: the episode's reward less the hidden score of the
    program that counted before the turn; none for the given program, which no turn wrote. A turn whose program does
    not take over, a cut-off one included, is credited with what the later turns made of the program before it."""
    final = records[records[-1]["counts"]]["reward"]
    return [None] + [final - records[r["counts"]]["reward"] for r in records[:-1]]


def returned(records: list[dict]) -> list[dict]:
    """One record per episode, in the order of the episodes: the turn whose program counts after its last turn, whose
    hidden score is the episode's reward. Episodes are told apart by their adapter or step (where the records have
    them), problem and episode."""
    episodes: dict[tuple, list[dict]] = {}
    for r in records:
        episodes.setdefault((r.get("adapter"), r.get("step"), r["problem"], r["episode"]), []).append(r)
    out = []
    for rs in episodes.values():
        turn = max(rs, key=lambda r: r["turn"])["counts"]
        out.append(next(r for r in rs if r["turn"] == turn))
    return out


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def summary(records: list[dict]) -> dict:
    """What a set of episodes shows (a probe, a step, an adapter's evaluation): over the episodes, the mean reward and
    the share whose returned program is valid, overall, by role and by family, and the share that return the given
    program; over the answers, the share cut off at the token limit and their mean length. Validity is reported next to
    every score, so that writing a program that runs is not mistaken for solving better."""
    episodes, answers = returned(records), [r for r in records if r["turn"] > 0]

    def by(key: str, what: str) -> dict:  # (a family without a role, which only a census plays, is in no role's)
        return {x: _mean(r[what] for r in episodes if r[key] == x)
                for x in sorted({r[key] for r in episodes} - {None})}

    return {"episodes": len(episodes), "score": _mean(r["reward"] for r in episodes),
            "valid": _mean(r["valid"] for r in episodes), "score_by_role": by("role", "reward"),
            "valid_by_role": by("role", "valid"), "score_by_family": by("family", "reward"),
            "given": _mean(r["turn"] == 0 for r in episodes),
            "truncated": _mean(r["finish_reason"] != "stop" for r in answers),
            "completion_tokens": _mean(r["completion_tokens"] for r in answers)}
