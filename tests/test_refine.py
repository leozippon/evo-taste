"""The refinement census: the practice instances, the feedback for every outcome (real sandbox runs), the turn an
episode returns, the blind refusal, and a whole census and its report with a stand-in model and the real sandbox."""

import contextlib
import json
import math
import types

import pytest

from evotaste import open_tasks, refine
from evotaste.open_tasks import family, harness, problems
from evotaste.open_tasks.core import program_text
from evotaste.prompts import SYSTEM_PROMPT, THINK_OFF
from evotaste.records import read_jsonl_gz
from evotaste.sampler import Sample
from evotaste.seeds import stable_seed
from tests import engine_fakes
from tests.test_open_tasks import INVALID, LATE

# every item in a bin of its own, under labels shuffled by an unseeded generator: valid, and not reproducible
UNSEEDED = ("```python\nimport random\n\ndef pack(sizes, capacity, seed):\n    bins = list(range(len(sizes)))\n"
            "    random.Random().shuffle(bins)\n    return bins\n```")
SYNTAX = "```python\ndef pack(sizes, capacity, seed):\n    return [0] *\n```"  # a syntax error at line 2


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A run whose probe problems are a bin-packing and a blackbox problem, with a stream step of two problems."""
    return engine_fakes.real_run_dir(tmp_path_factory.mktemp("refine"))


def test_practice_instances_are_of_the_problem_s_setting_and_none_of_its_hidden_or_the_stream_s(run_dir):
    probed = problems.probe(run_dir)
    others = [x for p in (*probed, *problems.stream(run_dir, 0)) for x in p["instances"]]
    for p, q in zip(probed, refine.practice_problems(list(probed))):
        assert len(q["instances"]) == len(q["anchors"]) == refine.PRACTICE
        same = ("id", "family", "setting", "params", "question", "time_limit_s", "memory_mb")
        assert {k: q[k] for k in same} == {k: p[k] for k in same}
        # a function of the problem's id and the index alone, so every episode of the problem sees the same ones
        assert [x["seed"] for x in q["instances"]] == [stable_seed("practice-run", p["id"], i)
                                                       for i in range(refine.PRACTICE)]
        assert not {x["seed"] for x in q["instances"]} & {x["seed"] for x in others}
        assert not any(x["instance"] == y["instance"] for x in q["instances"] for y in others)


def test_the_feedback_says_what_came_of_each_practice_instance(run_dir):
    q = refine.practice_problems([problems.probe(run_dir)[0]])[0]  # bin-packing
    fam = family(q["family"])
    texts = {"ok": engine_fakes.answer("bin-packing", "standard"), "crash": SYNTAX, "late": LATE, "invalid": INVALID,
             "nondeterministic": UNSEEDED}
    programs = {k: harness.extract_program(t, fam.function) for k, t in texts.items()}
    scored = dict(zip(texts, harness.evaluate([(fam, q, p) for p in programs.values()])))
    assert {k: r["status"] for k, r in scored.items()} == {k: k for k in texts}
    told = {k: refine.feedback(r["status"], programs[k], r, q, [r["reward"]], 4096).split("\n")
            for k, r in scored.items()}
    f, opening = refine.FEEDBACK, f"{refine.FEEDBACK['opening'].format(n=2)} {refine.FEEDBACK['scale']}"

    def each(kind: str, outcome) -> list[str]:  # the instance lines, from each instance's result and anchors
        return [f"- practice instance {i}: {outcome(x, t, r)}"
                for i, (x, (t, r)) in enumerate(zip(scored[kind]["instances"], q["anchors"]), 1)]

    assert told["ok"] == [opening, *each("ok", lambda x, t, r: f"score {x['score']:.2f}, objective value "
                                                               f"{x['value']:g} (trivial {t:g}, reference {r:g}), "
                                                               f"CPU time {x['cpu_s']:.2f} s of 2 s"),
                          f"{f['this best'].format(score=scored['ok']['reward'])} {f['counts']}", f["ask"]]
    # a syntax error names its line, which is the program's line as the model wrote it
    assert all(x["error"].startswith("SyntaxError") and "(solution.py, line 2)" in x["error"]
               for x in scored["crash"]["instances"])
    assert told["crash"] == [opening, *each("crash", lambda x, t, r: f"crashed: {x['error']}, at line 2 of your "
                                                                     "program: `return [0] *`"), f["ask"]]
    assert told["late"] == [opening, *[f"- practice instance {i}: stopped at the limit of 2 s of CPU time"
                                       for i in (1, 2)], f["ask"]]
    assert told["invalid"] == [opening, *each("invalid", lambda x, t, r: f"invalid answer: {x['error']}"), f["ask"]]
    assert all(x["error"].startswith("bin ") for x in scored["invalid"]["instances"])  # the checker's message
    # said once; its instances answered validly but score 0
    assert told["nondeterministic"][:2] == [opening, f["nondeterministic"]] and len(told["nondeterministic"]) == 5
    assert all(x.startswith(f"- practice instance {i}: score 0.00, objective value ")
               for i, x in enumerate(told["nondeterministic"][2:4], 1))
    nothing = harness.evaluate([(fam, q, None)])[0]
    assert refine.feedback("cut off", None, nothing, q, [0.0], 4096) == (
        f"Your answer was cut off at the token limit of 4096 tokens, so its program was not run.\n{f['ask']}")
    # the best program so far is the returned one: an earlier answer's, the latest of those tied
    assert refine.feedback("no program", None, nothing, q, [0.5, 0.5, 0.0], 4096).split("\n") == [
        "Your answer held no complete fenced Python code block, so no program was run.",
        f"The program of your answer 2 is the best so far, with a mean practice score of 0.50. {f['counts']}", f["ask"]]


def test_an_episode_returns_its_best_practice_turn_the_latest_on_ties_and_else_its_first():
    assert refine.returned([0.4]) == 1
    assert refine.returned([0.2, 0.5, 0.5, 0.1]) == 3
    assert refine.returned([0.6, 0.0, 0.3]) == 1
    assert refine.returned([0.0, 0.0, 0.0]) == 1  # no valid practice result: not the latest of the tied turns


def test_feedback_is_set_against_the_best_of_as_many_independent_first_attempts():
    # by problem, episode and turn: (practice score, hidden reward, returned turn); a reward above 0 is a valid program
    script = {("a", "training"): [[(.2, .3, 1), (.5, .6, 2), (0, 0, 2)], [(.2, .1, 1), (0, 0, 1), (.4, .45, 3)]],
              ("b", "selection"): [[(0, 0, 1), (.5, .6, 2), (.5, .7, 3)], [(0, 0, 1), (0, 0, 1), (0, 0, 1)]]}
    records = [{"problem": f"{f}/x", "family": f, "role": role, "episode": e, "turn": t, "practice": {"reward": p},
                "reward": r, "valid": r > 0, "returned": k, "completion_tokens": 5, "finish_reason": "stop"}
               for (f, role), episodes in script.items() for e, turns in enumerate(episodes)
               for t, (p, r, k) in enumerate(turns, 1)]
    scopes = refine.figures({"episodes": 2, "turns": 3}, records, 10)["scopes"]
    assert [x["turn"] for x in scopes["all"]["against"]] == [1, 2]  # k up to the episodes, not the turns
    keys = ("returned", "best_first", "difference", "returned_valid", "best_first_valid")
    by_k = {name: [[x[k]["value"] for k in keys] for x in scopes[name]["against"]] for name in refine.SCOPES}
    # a: the first attempts tie on practice, so the pick is the later one of the order, either of them in turn
    assert by_k["training"] == [pytest.approx([.2, .2, 0, 1, 1]), pytest.approx([.35, .2, .15, 1, 1])]
    # b: no first attempt has a practice score, so the pick is the first of the order, and it is not valid
    assert by_k["selection"] == [pytest.approx([0, 0, 0, 0, 0]), pytest.approx([.3, 0, .3, .5, 0])]
    assert by_k["all"] == [pytest.approx([.1, .1, 0, .5, .5]), pytest.approx([.325, .1, .225, .75, .5])]


def test_feedback_is_also_set_against_first_attempts_like_with_like():
    # by problem, episode and turn: (practice score, hidden reward, returned turn), None for a first answer cut off
    script = {("a", "training"): [[(.2, .3, 1), (.5, .6, 2)], [(.4, .5, 1), (.4, .2, 2)], [None, (.6, .8, 2)]],
              ("b", "selection"): [[None, (.5, .6, 2)], [None, (0, 0, 1)], [(0, 0, 1), (0, 0, 1)]]}
    records = [{"problem": f"{f}/x", "family": f, "role": role, "episode": e, "turn": t,
                "practice": {"reward": p}, "reward": r, "valid": r > 0, "returned": k, "completion_tokens": 5,
                "finish_reason": "stop" if turn else "length"}
               for (f, role), episodes in script.items() for e, turns in enumerate(episodes)
               for t, turn in enumerate(turns, 1) for p, r, k in [turn or (0, 0, 1)]]
    scopes = refine.figures({"episodes": 3, "turns": 2}, records, 10)["scopes"]
    keys = ("returned", "best_first", "difference")

    def values(name: str, k: int, part=lambda x: x) -> list:
        return [part(scopes[name]["against"][k - 1])[key]["value"] for key in keys]

    # a, as reported: the cut-off attempt is one of the three a first attempt is drawn from, and feedback leads
    assert values("training", 2) == pytest.approx([1.6 / 3, 1.3 / 3, .1], abs=1e-4)
    # a, like with like: the two episodes that began with a complete answer, against their two first attempts
    alike = scopes["training"]["against"]
    assert [x["complete_first"]["problems"] for x in alike] == [1, 1]
    assert values("training", 1, lambda x: x["complete_first"]) == pytest.approx([.4, .4, 0])
    assert values("training", 2, lambda x: x["complete_first"]) == pytest.approx([.4, .5, -.1])
    # b has one complete first answer: it counts for one attempt and is left out for two
    assert [x["complete_first"]["problems"] for x in scopes["selection"]["against"]] == [1, 0]
    assert values("selection", 2, lambda x: x["complete_first"]) == [None, None, None]
    assert [x["complete_first"]["problems"] for x in scopes["all"]["against"]] == [2, 1]
    assert values("all", 2, lambda x: x["complete_first"]) == pytest.approx([.4, .5, -.1])


def no_server(mp, served: list, sampler=None) -> None:
    """refine without a server: `sampler` serves in its place (none may be started without one)."""
    mp.setattr(refine, "revision", lambda name: "rev")
    mp.setattr(refine, "run_server", lambda run, overrides, label: types.SimpleNamespace())

    @contextlib.contextmanager
    def serving(server, name):
        assert sampler is not None, "a server was started"
        served.append(sampler())
        yield served[-1]
    mp.setattr(refine, "serving", serving)


def test_a_blind_family_is_refused_before_anything_is_built_or_served(tmp_path, monkeypatch):
    data = {"name": "blind", "training": {"steps": 1, "problems": 1, "rollouts": 2, "max_tokens": 12, "lr": 1e-3,
                                          "length": {"free": 6, "slope": 0.25}},
            "probes": {"every": 1, "max_tokens": 12}, "members": [{"id": "a", "seed": 1}]}
    run_dir = engine_fakes.write_run(tmp_path, data, [engine_fakes.stub_problem("tsp/x", "tsp")], [])
    no_server(monkeypatch, [])
    with pytest.raises(open_tasks.Blind):
        refine.census(engine_fakes.FakeRun(run_dir), refine.stage_dir(run_dir, "t"), "base", 2, 1, {})
    assert not (refine.stage_dir(run_dir, "t") / "practice.jsonl.gz").exists()


# ---------------------------------------------------------------------------------------------------------------
# A whole census, with a stand-in model that answers by a script and the real sandbox


class TextTokenizer(engine_fakes.FakeTokenizer):
    """The stand-in tokenizer, remembering the text of every prompt it encoded."""

    def __init__(self):
        self.texts = {}

    def __call__(self, text, add_special_tokens):
        out = super().__call__(text, add_special_tokens)
        self.texts[tuple(out.input_ids)] = text
        return out


class TextRun(engine_fakes.FakeRun):
    def load_tokenizer(self):
        return TextTokenizer()


# By family, per episode the answer of each turn: a reference program, one cut off at the token limit, or no program.
# The third episodes, whose turns all fail, are only in the seeded census.
SCRIPT = {"bin-packing": [["invalid", "standard", "trivial"], ["cut off", "trivial", "trivial"],
                          ["invalid", "cut off"]],
          "blackbox": [[None, "standard", "standard"], ["standard", "trivial", "invalid"], ["invalid", "cut off"]]}


class Scripted:
    """Answers each request by SCRIPT, recognising its problem, episode and turn by its seed."""

    def __init__(self, run):
        self.run, self.requests = run, []
        self.script = {stable_seed("refine", "base", p["id"], e, t): (p["family"], kind) for p in run.probed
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
def censused(run_dir):
    """A census of two episodes of three turns at each of the run's two probe problems."""
    run, served = TextRun(run_dir), []
    with pytest.MonkeyPatch.context() as mp:
        no_server(mp, served, lambda: Scripted(run))
        refine.census(run, refine.stage_dir(run_dir, "t3"), "base", 3, 2, {})
    return run, served


def test_a_census_converses_turn_by_turn_and_scores_every_turn(censused, monkeypatch):
    run, served = censused
    settings, records = refine.read(run.dir, "t3")
    assert len(served) == 1 and len(records) == 2 * 2 * 3
    episodes = {}
    for r in records:
        episodes.setdefault((r["family"], r["episode"]), []).append(r)
    assert all([r["turn"] for r in rs] == [1, 2, 3] for rs in episodes.values())
    assert {k: [r["status"] for r in rs] for k, rs in episodes.items()} == {
        ("bin-packing", 0): ["invalid", "ok", "ok"], ("bin-packing", 1): ["cut off", "ok", "ok"],
        ("blackbox", 0): ["no program", "ok", "ok"], ("blackbox", 1): ["ok", "ok", "invalid"]}
    assert {k: [r["returned"] for r in rs] for k, rs in episodes.items()} == {
        ("bin-packing", 0): [1, 2, 2], ("bin-packing", 1): [1, 2, 3], ("blackbox", 0): [1, 2, 3],
        ("blackbox", 1): [1, 1, 1]}
    # every episode of a problem has the same practice instances: the trivial program scores the same on them
    trivial = [[(x["status"], x["value"], x["score"]) for x in r["practice"]["instances"]] for r in records
               if r["family"] == "bin-packing" and r["turn"] > 1 and (r["episode"], r["turn"]) != (0, 2)]
    assert len(trivial) == 3 and trivial[0] == trivial[1] == trivial[2]
    assert [x[2] for x in trivial[0]] == pytest.approx([0.3, 0.3])
    # what the model is told: the practice results (never the hidden ones) of the turn's program on its problem's
    # practice problem, the best program of the turns so far, or why nothing ran
    practice = {q["id"]: q for q in read_jsonl_gz(refine.stage_dir(run.dir, "t3") / "practice.jsonl.gz")}
    assert all(r["feedback"] == refine.feedback(r["status"], r["program"], r["practice"], practice[r["problem"]],
                                                [s["practice"]["reward"] for s in rs[:r["turn"]]],
                                                run.cfg.probes.max_tokens) for rs in episodes.values() for r in rs)
    b0, b1, x0 = episodes[("bin-packing", 0)], episodes[("bin-packing", 1)], episodes[("blackbox", 0)]
    assert [f"score {x['score']:.2f}, " in b0[1]["feedback"] for x in b0[1]["practice"]["instances"]] == [True, True]
    assert "The program of your answer 2 is the best so far" in b0[2]["feedback"]
    assert b0[0]["feedback"].count(": invalid answer: bin ") == 2
    assert b1[0]["feedback"].startswith(refine.FEEDBACK["cut off"].format(max_tokens=run.cfg.probes.max_tokens))
    assert b1[0]["practice"]["status"] == "no program" and x0[0]["feedback"].startswith(refine.FEEDBACK["no program"])
    # turn 1 is an ordinary attempt's prompt; later turns hold the whole conversation
    sampler = served[0]
    asked = {(p["id"], e, t): r for p in run.probed for e in (0, 1) for t in (1, 2, 3) for r in sampler.requests
             if r.seed == stable_seed("refine", "base", p["id"], e, t)}
    assert len(asked) == len(sampler.requests) == 12
    assert {(r.n, r.max_tokens, r.temperature) for r in sampler.requests} == {(1, run.cfg.probes.max_tokens, 1.0)}
    p = run.probed[0]
    assert asked[(p["id"], 0, 1)].prompt == run.prompt(p["question"])
    assert run.tokenizer.texts[tuple(asked[(p["id"], 0, 3)].prompt)] == "\n".join(
        [SYSTEM_PROMPT, p["question"], b0[0]["text"], b0[0]["feedback"], b0[1]["text"], b0[1]["feedback"]]) + THINK_OFF
    assert all(r["prompt_tokens"] == len(asked[(r["problem"], r["episode"], r["turn"])].prompt) for r in records)
    # a complete census is not made again, and its tag is one census
    served.clear()
    no_server(monkeypatch, served)
    refine.census(run, refine.stage_dir(run.dir, "t3"), "base", 3, 2, {})
    with pytest.raises(SystemExit, match="other settings"):
        refine.census(run, refine.stage_dir(run.dir, "t3"), "base", 4, 2, {})
    # a prompt that does not leave the answer its tokens in the context stops the census
    no_server(monkeypatch, served, lambda: Scripted(run))
    monkeypatch.setattr(refine, "CONTEXT", run.cfg.probes.max_tokens + 3)
    with pytest.raises(RuntimeError, match="in the context of 15"):
        refine.census(run, refine.stage_dir(run.dir, "short"), "base", 3, 2, {})
    assert served[0].requests == []


def test_the_report(censused, tmp_path, monkeypatch):
    run, _ = censused
    monkeypatch.chdir(tmp_path)
    text = refine.write_report(run.dir, "t3")
    out = tmp_path / "results" / "real" / "refine" / "t3"
    assert (out / "report.txt").read_text() == text
    fg = json.loads((out / "figures.json").read_text())
    assert list(fg["scopes"]) == ["all", "training", "selection", "bin-packing", "blackbox"]
    turns, after = fg["scopes"]["all"]["turns"], fg["scopes"]["all"]["after"]
    value = lambda key: [t[key]["value"] for t in turns]  # noqa: E731
    assert value("valid") == [0.25, 1.0, 0.75] and value("cut_off") == [0.25, 0.0, 0.0]
    assert value("tokens") == [5.0, 5.0, 5.0]
    assert (after[0]["not_valid"], after[0]["valid_next"]["value"]) == (3, 1.0)
    assert (after[1]["valid"], after[1]["still_valid"]["value"], after[1]["higher"]["value"],
            after[1]["lower"]["value"]) == (4, 0.75, 0.0, 0.5)
    # at turn 3 the episodes return bin-packing's standard and trivial programs and blackbox's standard one twice
    _, records = refine.read(run.dir, "t3")
    reward = {(r["family"], r["episode"], r["turn"]): r["reward"] for r in records}
    b, x = reward[("bin-packing", 0, 2)], reward[("blackbox", 0, 2)]
    assert reward[("bin-packing", 1, 3)] == pytest.approx(0.3) and reward[("blackbox", 1, 1)] == x
    assert value("returned")[2] == pytest.approx(((b + 0.3) / 2 + x) / 2, abs=1e-4)
    assert value("gain")[2] == pytest.approx(((b + 0.3) / 2 + x / 2) / 2, abs=1e-4)
    assert value("sd")[2] == pytest.approx(abs(b - 0.3) / math.sqrt(2) / 2, abs=1e-4)
    assert value("best_minus_mean")[2] == pytest.approx(abs(b - 0.3) / 2 / 2, abs=1e-4)
    assert value("gain")[0] == 0.0 and all(t["returned"]["ci"][0] is not None for t in turns)
    assert "bin-packing" in text and "3. The next turn" in text and "6. Feedback against independent" in text


@pytest.fixture(scope="module")
def seeded(run_dir):
    """A seeded census of three episodes of two turns at each of the run's two probe problems."""
    run, served = TextRun(run_dir), []
    with pytest.MonkeyPatch.context() as mp:
        no_server(mp, served, lambda: Scripted(run))
        refine.census(run, refine.stage_dir(run_dir, "s2"), "base", 2, 3, {}, seeded=True)
    return run, served


def test_a_seeded_episode_starts_from_the_trivial_program_as_turn_0(seeded, censused, tmp_path, monkeypatch):
    run, served = seeded
    settings, records = refine.read(run.dir, "s2")
    assert settings["seeded"] is True and settings["given"] == refine.GIVEN
    turn = {(r["family"], r["episode"], r["turn"]): r for r in records}
    assert sorted(turn) == [(f, e, t) for f in ("bin-packing", "blackbox") for e in range(3) for t in range(3)]
    # turn 0 is the trivial program, scored as a turn's program is on the hidden and the practice instances
    for f in ("bin-packing", "blackbox"):
        r = turn[(f, 0, 0)]
        assert r["program"].strip() == program_text(family(f), "trivial").strip()
        assert (r["status"], r["completion_tokens"], r["prompt_tokens"], r["returned"]) == ("ok", 0, None, 0)
        assert r["reward"] == pytest.approx(0.3)
        assert [x["score"] for x in r["practice"]["instances"]] == pytest.approx([0.3, 0.3])
    # the first message is the question, the program and its feedback
    p, r = run.probed[0], turn[("bin-packing", 0, 0)]
    practice = {q["id"]: q for q in read_jsonl_gz(refine.stage_dir(run.dir, "s2") / "practice.jsonl.gz")}
    assert r["feedback"] == refine.feedback("ok", r["program"], r["practice"], practice[p["id"]],
                                            [r["practice"]["reward"]], run.cfg.probes.max_tokens, 0)
    assert r["feedback"].startswith(refine.GIVEN["opening"].format(n=2))
    assert "- practice instance 1: score 0.30, objective value " in r["feedback"]
    asked = next(q for q in served[0].requests if q.seed == stable_seed("refine", "base", p["id"], 0, 1))
    assert run.tokenizer.texts[tuple(asked.prompt)] == "\n".join(
        [SYSTEM_PROMPT, f"{p['question']}\n\n{refine.given(p)}\n\n{r['feedback']}"]) + THINK_OFF
    # it is returned while no turn beats it, the latest of the tied on ties, and the best-so-far line names it
    assert [[turn[("bin-packing", e, t)]["returned"] for t in range(3)] for e in range(3)] == [[0, 0, 2], [0, 0, 2],
                                                                                               [0, 0, 0]]
    assert refine.GIVEN["best"].format(score=0.3) in turn[("bin-packing", 2, 2)]["feedback"]
    # the report: a row for turn 0, an episode whose turns all fail returns the given program's hidden reward, and the
    # control chooses among the given program too (every first turn at bin-packing fails)
    monkeypatch.chdir(tmp_path)
    text = refine.write_report(run.dir, "s2")
    fg = json.loads((tmp_path / "results" / "real" / "refine" / "s2" / "figures.json").read_text())
    assert fg["settings"]["seeded"] is True and [t["turn"] for t in fg["scopes"]["all"]["turns"]] == [0, 1, 2]
    bins, reward = fg["scopes"]["bin-packing"], (lambda e, t: turn[("bin-packing", e, t)]["reward"])
    assert bins["turns"][2]["returned"]["value"] == pytest.approx((reward(0, 2) + reward(1, 2) + reward(2, 0)) / 3,
                                                                  abs=1e-4)
    assert [x["best_first"]["value"] for x in bins["against"]] == pytest.approx([0.3, 0.3], abs=1e-4)
    assert [x["best_first_valid"]["value"] for x in bins["against"]] == [1.0, 1.0]
    assert "from its family's trivial program, turn 0" in text
    # a seeded tag is not resumed unseeded, nor an unseeded one seeded
    no_server(monkeypatch, [])
    for tag, turns, episodes, given in (("s2", 2, 3, False), ("t3", 3, 2, True)):
        with pytest.raises(SystemExit, match="other settings"):
            refine.census(run, refine.stage_dir(run.dir, tag), "base", turns, episodes, {}, given)


def test_a_census_under_another_system_sentence_prompts_with_it_and_records_it(run_dir, tmp_path, monkeypatch):
    run, served = TextRun(run_dir), []
    no_server(monkeypatch, served, lambda: Scripted(run))
    refine.census(run, refine.stage_dir(run_dir, "brief"), "base", 2, 2, {}, system="The program only.")
    settings, records = refine.read(run.dir, "brief")
    assert settings["system"] == "The program only." and len(records) == 2 * 2 * 2
    prompts = [run.tokenizer.texts[tuple(r.prompt)] for r in served[0].requests]
    assert len(prompts) == 8 and all("The program only." in p and SYSTEM_PROMPT not in p for p in prompts)
    monkeypatch.chdir(tmp_path)
    assert "System sentence: The program only." in refine.write_report(run.dir, "brief")
    # a tag made under the default sentence is not resumed under another
    with pytest.raises(SystemExit, match="other settings"):
        refine.census(run, refine.stage_dir(run.dir, "t3"), "base", 3, 2, {}, system="The program only.")


def test_a_census_with_another_token_limit_asks_for_it_and_records_it(run_dir, monkeypatch):
    run, served = TextRun(run_dir), []
    no_server(monkeypatch, served, lambda: Scripted(run))
    refine.census(run, refine.stage_dir(run_dir, "roomy"), "base", 2, 2, {}, max_tokens=6144)
    assert refine.read(run.dir, "roomy")[0]["max_tokens"] == 6144
    assert {r.max_tokens for r in served[0].requests} == {6144} != {run.cfg.probes.max_tokens}
    with pytest.raises(SystemExit, match="at least 1"):
        refine.census(run, refine.stage_dir(run.dir, "none"), "base", 2, 2, {}, max_tokens=0)
