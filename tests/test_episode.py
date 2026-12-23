"""Episodes: the practice instances, the program that counts, the feedback for every outcome (real sandbox runs) and
its longest form inside the context, and whole episodes with a stand-in model that answers by a script and the real
sandbox."""

import os
from pathlib import Path

import pytest

from evotaste import config, episode
from evotaste.episode import TEXTS
from evotaste.open_tasks import family, harness, problems, roles
from evotaste.open_tasks.core import program_text
from evotaste.prompts import THINK_OFF
from evotaste.sampler import Sample
from evotaste.seeds import stable_seed
from tests import engine_fakes
from tests.test_open_tasks import INVALID, LATE

# every item in a bin of its own, under labels shuffled by an unseeded generator: valid, and not reproducible
UNSEEDED = ("```python\nimport random\n\ndef pack(sizes, capacity, seed):\n    bins = list(range(len(sizes)))\n"
            "    random.Random().shuffle(bins)\n    return bins\n```")
SYNTAX = "```python\ndef pack(sizes, capacity, seed):\n    return [0] *\n```"  # a syntax error at line 2
SETTINGS = config.Episode(turns=3, max_tokens=4096, context=32768, system="Be exact.", texts=TEXTS)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A run whose probe problems are a bin-packing and a blackbox problem, with a stream step of two problems."""
    return engine_fakes.real_run_dir(tmp_path_factory.mktemp("episode"))


def test_practice_instances_are_of_the_problem_s_setting_and_none_of_its_hidden_or_the_stream_s(run_dir):
    probed = problems.probe(run_dir)
    others = [x for p in (*probed, *problems.stream(run_dir, 0)) for x in p["instances"]]
    for p in probed:
        q = episode.practice(p)
        assert len(q["instances"]) == len(q["anchors"]) == problems.PRACTICE and "practice" not in q
        assert {k: q[k] for k in p if k not in ("instances", "anchors", "practice")} == {
            k: p[k] for k in p if k not in ("instances", "anchors", "practice")}
        # a function of the problem's id and the index alone, so every episode of the problem sees the same ones
        assert [x["seed"] for x in q["instances"]] == [stable_seed("practice-run", p["id"], i)
                                                       for i in range(problems.PRACTICE)]
        assert not {x["seed"] for x in q["instances"]} & {x["seed"] for x in others}
        assert not any(x["instance"] == y["instance"] for x in q["instances"] for y in others)


def test_the_given_program_counts_until_a_later_one_beats_it_strictly_and_ties_keep_the_earliest():
    assert episode.counts([0.3]) == 0
    assert episode.counts([0.3, 0.3, 0.2]) == 0  # a tie with the given program does not take over
    assert episode.counts([0.3, 0.5, 0.5, 0.4]) == 1  # the earliest of the best
    assert episode.counts([0.3, 0.2, 0.6, 0.6]) == 2
    assert episode.counts([0.3, 0.0, 0.0, 0.0]) == 0  # every turn failed: the given program


def turns(*rows):
    """Records of one episode from (practice score, hidden score) per turn, turn 0 the given program."""
    scores = [practice for practice, _ in rows]
    return [{"turn": t, "reward": hidden, "counts": episode.counts(scores[:t + 1])} for t, (_, hidden) in enumerate(rows)]


def test_a_turn_is_credited_with_the_episode_s_reward_less_the_program_it_was_given_to_improve():
    # turn 1 takes over (0.5), turn 2 does not (a cut-off turn: practice 0), turn 3 does (0.8): the reward is 0.75
    records = turns((0.3, 0.3), (0.5, 0.45), (0.0, 0.0), (0.8, 0.75))
    assert episode.credit(records) == pytest.approx([None, 0.45, 0.3, 0.3])
    # a last turn that does not take over earns nothing, and neither does any turn of an episode that returns the given
    assert episode.credit(turns((0.3, 0.3), (0.6, 0.6), (0.4, 0.9)))[2] == 0.0
    assert episode.credit(turns((0.3, 0.3), (0.2, 0.9), (0.0, 0.0))) == [None, 0.0, 0.0]
    # the program is chosen on practice and paid on hidden instances: a turn can earn less than nothing
    assert episode.credit(turns((0.3, 0.3), (0.5, 0.1))) == pytest.approx([None, -0.2])


def test_the_feedback_says_what_came_of_each_practice_instance(run_dir):
    p = problems.probe(run_dir)[0]  # bin-packing
    fam, q = family(p["family"]), episode.practice(p)
    texts = {"ok": engine_fakes.answer("bin-packing", "standard"), "crash": SYNTAX, "late": LATE, "invalid": INVALID,
             "nondeterministic": UNSEEDED}
    programs = {k: harness.extract_program(t, fam.function) for k, t in texts.items()}
    scored = dict(zip(texts, harness.evaluate([(fam, q, x) for x in programs.values()])))
    assert {k: r["status"] for k, r in scored.items()} == {k: k for k in texts}
    told = {k: episode.feedback(r, programs[k], p, [0.3, r["reward"]], SETTINGS).split("\n") for k, r in scored.items()}
    opening = f"{TEXTS['opening'].format(n=2)} {TEXTS['scale']}"
    given = f"{TEXTS['given counts'].format(score=0.3)} {TEXTS['rule']}"

    def each(kind: str, outcome) -> list[str]:  # the instance lines, from each instance's result and anchors
        return [f"- practice instance {i}: {outcome(x, t, r)}"
                for i, (x, (t, r)) in enumerate(zip(scored[kind]["instances"], q["anchors"]), 1)]

    assert told["ok"] == [opening, *each("ok", lambda x, t, r: f"score {x['score']:.2f}, objective value "
                                                               f"{x['value']:g} (trivial {t:g}, reference {r:g}), "
                                                               f"CPU time {x['cpu_s']:.2f} s of 2 s"),
                          f"{TEXTS['this counts'].format(score=scored['ok']['reward'])} {TEXTS['rule']}",
                          TEXTS["ask"]]
    # a syntax error names its line, which is the program's line as the model wrote it
    assert all(x["error"].startswith("SyntaxError") and "(solution.py, line 2)" in x["error"] and x["line"] == 2
               for x in scored["crash"]["instances"])
    assert told["crash"] == [opening, *each("crash", lambda x, t, r: f"crashed: {x['error']}, at line 2 of your "
                                                                     "program: `return [0] *`"), given, TEXTS["ask"]]
    assert told["late"] == [opening, *[f"- practice instance {i}: stopped at the limit of 2 s of CPU time"
                                       for i in (1, 2)], given, TEXTS["ask"]]
    assert told["invalid"] == [opening, *each("invalid", lambda x, t, r: f"invalid answer: {x['error']}"), given,
                               TEXTS["ask"]]
    assert all(x["error"].startswith("bin ") for x in scored["invalid"]["instances"])  # the checker's message
    # said once; its instances answered validly but score 0
    assert told["nondeterministic"][:2] == [opening, TEXTS["nondeterministic"]] and len(told["nondeterministic"]) == 6
    assert all(x.startswith(f"- practice instance {i}: score 0.00, objective value ")
               for i, x in enumerate(told["nondeterministic"][2:4], 1))
    nothing = {**harness.evaluate([(fam, q, None)])[0], "status": "cut off"}
    assert episode.feedback(nothing, None, p, [0.3, 0.0], SETTINGS) == "\n".join([
        "Your answer was cut off at the token limit of 4096 tokens, so its program was not run.", given, TEXTS["ask"]])
    # the program that counts: an earlier answer's, the earliest of those tied
    told = episode.feedback({**nothing, "status": "no program"}, None, p, [0.3, 0.5, 0.5, 0.0], SETTINGS)
    assert told.split("\n") == [
        "Your answer held no complete fenced Python code block, so no program was run.",
        f"The program of your answer 1 is the best so far, with a mean practice score of 0.50. {TEXTS['rule']}",
        TEXTS["ask"]]


# A crash in a function the program calls, whose message and line run past their cuts in four-byte characters
LONGEST_CRASH = ("def fail():\n    raise ValueError('\U0001D11E' * 1000)  # " + "\U00010348" * 100 + "\n\n"
                 "def pack(sizes, capacity, seed):\n    return fail()\n")


def test_a_crash_names_the_line_it_arose_at_and_both_are_cut_to_fixed_lengths_in_bytes(run_dir):
    p = problems.probe(run_dir)[0]
    scored = harness.evaluate([(family(p["family"]), episode.practice(p), LONGEST_CRASH)])[0]
    assert scored["status"] == "crash" and [x["line"] for x in scored["instances"]] == [2, 2]  # where it was raised
    told = episode.feedback(scored, LONGEST_CRASH, p, [0.3, 0.0], SETTINGS).split("\n")
    error = "ValueError: " + "\U0001D11E" * 72  # 300 bytes: the harness kept 300 characters
    quoted = LONGEST_CRASH.split("\n")[1].strip().encode()[:episode.LINE_BYTES].decode(errors="ignore")
    assert told[1:3] == [f"- practice instance {i}: crashed: {error}, at line 2 of your program: `{quoted}`"
                         for i in (1, 2)]
    assert len(error.encode()) == episode.ERROR_BYTES and episode.LINE_BYTES - 4 < len(quoted.encode()) <= 160


# The 27B's tokenizer in this machine's model store, read when the tests are collected, before their roots replace it
TOKENIZER = Path(os.environ.get("EVOTASTE_MODELS", "/nonexistent")) / "Qwen3.8-27B-FP8"


@pytest.mark.skipif(not (TOKENIZER / "tokenizer.json").exists(), reason="the 27B's tokenizer is not on this machine")
def test_four_turns_at_the_limit_fit_the_context_after_the_longest_feedback(run_dir):
    """The prompt of turn 4 of the longest first message of every training and selection family's setting, after three
    answers at the limit of 6,144 tokens each followed by the longest feedback there is (both practice instances
    crashed past both cuts, and not reproducible), leaves the fourth answer's 6,144 tokens in the context of 32,768."""
    from transformers import AutoTokenizer

    tok, at_limit = AutoTokenizer.from_pretrained(TOKENIZER), config.Episode(4, 6144, 32768, "", TEXTS)
    p = problems.probe(run_dir)[0]
    crashed = {**harness.evaluate([(family(p["family"]), episode.practice(p), LONGEST_CRASH)])[0],
               "reproducible": False}
    longest = episode.feedback(crashed, LONGEST_CRASH, p, [0.3, 0.5, 0.0, 0.0], at_limit)
    given = {"status": "ok", "reproducible": True, "instances": [
        {"status": "ok", "value": -1.234567e-05, "score": 0.3, "cpu_s": 1.99, "error": None, "line": None}] * 2}
    turn4 = []
    for name in sorted(n for n, role in roles().items() if role in ("training", "selection")):
        for setting, params in family(name).settings.items():
            q = {"family": name, "question": problems.question(family(name), params), "time_limit_s": 2,
                 "practice": {"anchors": [[-1.234567e-05, -9.876543e-05]] * 2}}
            first = (f"{q['question']}\n\n{episode.given(q, at_limit)}\n\n"
                     f"{episode.feedback(given, None, q, [0.3], at_limit)}")
            messages = [{"role": "system", "content": "Reason step by step, then give your final answer in exactly the "
                                                       "form the problem asks for."},
                        {"role": "user", "content": first}]
            messages += [{"role": "assistant", "content": ""}, {"role": "user", "content": longest}] * 3
            turn4.append((len(episode.conversation(tok, messages)) + 4 * 6144, f"{name}/{setting}"))
    assert max(turn4) <= (32768, ""), max(turn4)


# ---------------------------------------------------------------------------------------------------------------
# Whole episodes, with a stand-in model that answers by a script and the real sandbox


class TextTokenizer(engine_fakes.FakeTokenizer):
    """The stand-in tokenizer, remembering the text of every prompt it encoded."""

    def __init__(self):
        self.texts = {}

    def __call__(self, text, add_special_tokens):
        out = super().__call__(text, add_special_tokens)
        self.texts[tuple(out.input_ids)] = text
        return out


# By family, per episode the answer of each turn: a reference program, one cut off at the token limit, or no program.
SCRIPT = {"bin-packing": [["invalid", "standard", "trivial"], ["cut off", "trivial", "standard"],
                          ["invalid", "cut off", None]],
          "blackbox": [[None, "standard", "standard"], ["standard", "trivial", "invalid"], ["invalid", "cut off", None]]}


def seed(p, e, t):
    return stable_seed("episode", "test", p["id"], e, t)


class Scripted:
    """Answers each request by SCRIPT, recognising its problem, episode and turn by its seed."""

    def __init__(self, probed):
        self.requests = []
        self.script = {seed(p, e, t): (p["family"], kind) for p in probed
                       for e, kinds in enumerate(SCRIPT[p["family"]]) for t, kind in enumerate(kinds, 1)}

    def generate(self, requests):
        self.requests += requests
        out = []
        for r in requests:
            name, kind = self.script[r.seed]
            text = engine_fakes.answer(name, "standard" if kind == "cut off" else kind)
            out.append([Sample(text, [1] * 5, "length" if kind == "cut off" else "stop", [-0.5] * 5)])
        return out


@pytest.fixture(scope="module")
def played(run_dir):
    probed = problems.probe(run_dir)
    tokenizer, sampler = TextTokenizer(), Scripted(probed)
    jobs = [(p, e) for p in probed for e in range(3)]
    return probed, tokenizer, sampler, episode.play(tokenizer, sampler, "m", jobs, SETTINGS, seed)


def test_an_episode_converses_turn_by_turn_and_scores_every_turn(played):
    probed, tokenizer, sampler, out = played
    episodes = {(rs[0]["family"], rs[0]["episode"]): rs for rs, _ in out}
    assert all([r["turn"] for r in rs] == [0, 1, 2, 3] for rs in episodes.values())
    assert {k: [r["status"] for r in rs] for k, rs in episodes.items()} == {
        ("bin-packing", 0): ["ok", "invalid", "ok", "ok"], ("bin-packing", 1): ["ok", "cut off", "ok", "ok"],
        ("bin-packing", 2): ["ok", "invalid", "cut off", "no program"],
        ("blackbox", 0): ["ok", "no program", "ok", "ok"], ("blackbox", 1): ["ok", "ok", "ok", "invalid"],
        ("blackbox", 2): ["ok", "invalid", "cut off", "no program"]}
    # the given program counts until a turn beats it on the practice instances; a trivial program only ties with it
    assert {k: [r["counts"] for r in rs] for k, rs in episodes.items()} == {
        ("bin-packing", 0): [0, 0, 2, 2], ("bin-packing", 1): [0, 0, 0, 3], ("bin-packing", 2): [0, 0, 0, 0],
        ("blackbox", 0): [0, 0, 2, 2], ("blackbox", 1): [0, 1, 1, 1], ("blackbox", 2): [0, 0, 0, 0]}
    # turn 0 is the trivial program, scored once per problem as a turn's program is, and the same in every episode
    for f in ("bin-packing", "blackbox"):
        zero = [{k: v for k, v in episodes[(f, e)][0].items() if k != "episode"} for e in range(3)]
        assert all(r == zero[0] for r in zero)
        assert zero[0]["program"].strip() == program_text(family(f), "trivial").strip()
        assert (zero[0]["completion_tokens"], zero[0]["prompt_tokens"], zero[0]["counts"]) == (0, None, 0)
        assert zero[0]["reward"] == pytest.approx(0.3)
        assert [x["score"] for x in zero[0]["practice"]["instances"]] == pytest.approx([0.3, 0.3])
        assert zero[0]["feedback"].startswith(TEXTS["given opening"].format(n=2))
    # what the model is told: the practice results (never the hidden ones) and the program that counts
    for rs in episodes.values():
        for r in rs:
            p = next(q for q in probed if q["id"] == r["problem"])
            assert r["feedback"] == episode.feedback(r["practice"], r["program"], p,
                                                     [s["practice"]["reward"] for s in rs[:r["turn"] + 1]], SETTINGS)
            assert set(r["practice"]) == set(episode.PRACTICE_KEYS)
    assert "The program of your answer 2 is the best so far" in episodes[("bin-packing", 0)][3]["feedback"]
    assert episodes[("bin-packing", 1)][1]["feedback"].startswith(TEXTS["cut off"].format(max_tokens=4096))
    # every turn's prompt is the whole conversation before it, with the given program in the first user message
    asked = {r.seed: r for r in sampler.requests}
    assert len(asked) == len(sampler.requests) == 18
    assert {(r.n, r.max_tokens, r.temperature) for r in sampler.requests} == {(1, 4096, 1.0)}
    p, b0 = probed[0], episodes[("bin-packing", 0)]
    first = f"{p['question']}\n\n{episode.given(p, SETTINGS)}\n\n{b0[0]['feedback']}"
    assert tokenizer.texts[tuple(asked[seed(p, 0, 1)].prompt)] == "\n".join(["Be exact.", first]) + THINK_OFF
    # the first message tells the answer's token limit after the question, and no later one repeats it
    limit = ("An answer may be at most 4096 tokens long, reasoning included. A longer one is cut off and its program "
             "is not run.")
    assert first.startswith(f"{p['question']}\n\n{limit}\n\nHere is a valid program")
    assert tokenizer.texts[tuple(asked[seed(p, 0, 3)].prompt)] == "\n".join(
        ["Be exact.", first, b0[1]["text"], b0[1]["feedback"], b0[2]["text"], b0[2]["feedback"]]) + THINK_OFF
    assert tokenizer.texts[tuple(asked[seed(p, 0, 3)].prompt)].count("An answer may be at most") == 1
    # an answered turn keeps the ids sent and the sample, which its record describes
    for rs, turns in out:
        for r, turn in zip(rs[1:], turns):
            req = asked[seed(next(q for q in probed if q["id"] == r["problem"]), r["episode"], r["turn"])]
            assert turn.prompt == req.prompt and r["prompt_tokens"] == len(req.prompt)
            assert (r["text"], r["completion_tokens"], r["logprob"]) == (turn.sample.text, 5, -2.5)


def test_one_program_per_episode_and_the_summary(played):
    _, _, _, out = played
    records = [r for rs, _ in out for r in rs]
    kept = episode.returned(records)
    assert [(r["family"], r["episode"], r["turn"]) for r in kept] == [
        ("bin-packing", 0, 2), ("bin-packing", 1, 3), ("bin-packing", 2, 0), ("blackbox", 0, 2), ("blackbox", 1, 1),
        ("blackbox", 2, 0)]
    s = episode.summary(records)
    assert (s["episodes"], s["given"]) == (6, pytest.approx(2 / 6))
    assert s["score"] == pytest.approx(sum(r["reward"] for r in kept) / 6)
    assert s["truncated"] == pytest.approx(3 / 18) and s["completion_tokens"] == 5


def test_the_hidden_scores_never_reach_a_prompt(run_dir, monkeypatch):
    probed, real, seen = problems.probe(run_dir), episode.score_attempts, {}

    def scorer(hidden):
        """The real scorer, with every practice result (whose CPU times vary between runs) the one first seen, and
        the hidden ones changed by `hidden`. A hidden problem has its practice instances beside them, a practice
        problem does not."""
        def score(jobs):
            out = real(jobs)
            for k, (q, text, finish) in enumerate(jobs):
                if "practice" in q:
                    out[k] = hidden(out[k])
                else:
                    out[k] = seen.setdefault((q["id"], text, finish), out[k])
            return out
        return score

    def changed(r):  # every hidden figure: the reward, the status, and each instance's value and score
        return {**r, "reward": 1 - r["reward"], "status": "late",
                "instances": [{**x, "value": None if x["value"] is None else 3 * x["value"] + 1, "score": 1 - x["score"]}
                              for x in r["instances"]]}

    elsewhere = [{**p, "anchors": [[3 * t + 1, 3 * r + 1] for t, r in p["anchors"]]} for p in probed]  # trivial, ref
    prompts = []
    for hidden, problems_played in ((lambda r: r, probed), (changed, elsewhere)):
        monkeypatch.setattr(episode, "score_attempts", scorer(hidden))
        sampler = Scripted(problems_played)
        episode.play(TextTokenizer(), sampler, "m", [(p, e) for p in problems_played for e in range(3)], SETTINGS,
                     seed)
        prompts.append([r.prompt for r in sampler.requests])
    assert len(prompts[0]) == 18 and prompts[0] == prompts[1]


def test_a_prompt_beyond_the_context_stops_before_anything_is_generated(run_dir):
    probed = problems.probe(run_dir)
    sampler = Scripted(probed)
    with pytest.raises(RuntimeError, match="in the context of 4100"):
        episode.play(TextTokenizer(), sampler, "m", [(probed[0], 0)],
                     config.Episode(turns=2, max_tokens=4096, context=4100, system="s", texts=TEXTS), seed)
    assert sampler.requests == []
