"""The refinement report: its figures against as many independent first attempts, and the census (the base model's
evaluation by episodes) and its report with a stand-in model and the real sandbox."""

import contextlib
import json

import pytest

from evotaste import episode, evaluate, refine
from evotaste.seeds import stable_seed
from tests import engine_fakes
from tests.test_episode import SCRIPT, Scripted, TextTokenizer

CENSUS = {"turns": 3, "max_tokens": 4096, "context": 32768, "system": "Be exact."}


def records_of(script: dict) -> list[dict]:
    """Records from a script: by (family, role), per episode its answers' (practice score, hidden reward), None for
    one cut off; turn 0 is the given program (0.3, 0.3), and a reward above 0 is a valid program, one of 0 an invalid
    one."""
    out = []
    for (f, role), episodes in script.items():
        for e, turns in enumerate(episodes):
            scores = []
            for t, turn in enumerate([(.3, .3), *turns]):
                p, r = turn or (0, 0)
                scores.append(p)
                out.append({"problem": f"{f}/x", "family": f, "role": role, "episode": e, "turn": t,
                            "practice": {"reward": p}, "reward": r, "valid": r > 0, "program": turn and f"p{t}",
                            "status": "ok" if r > 0 else "invalid" if turn else "cut off",
                            "instances": [{"cpu_s": 1.0}] if r > 0 else [],
                            "counts": episode.counts(scores), "completion_tokens": 5,
                            "finish_reason": "stop" if turn else "length"})
    return out


def test_feedback_is_set_against_the_program_that_counts_among_as_many_independent_first_attempts():
    records = records_of({("a", "training"): [[(.2, .3), (.5, .6)], [(.4, .5), (.4, .2)]],
                          ("b", "selection"): [[(0, 0), (0, 0)], [(0, 0), (.5, .6)]]})
    scopes = refine.figures({"episodes": 2, "turns": 2}, records, 10)["scopes"]
    keys = ("returned", "best_first", "difference", "returned_valid", "best_first_valid")
    by_k = {name: [[x[k]["value"] for k in keys] for x in scopes[name]["against"]] for name in refine.SCOPES}
    # a: a first attempt at .2 does not beat the given program, one at .4 does; a tie of turns keeps the earlier one
    assert by_k["training"] == [pytest.approx([.4, .4, 0, 1, 1]), pytest.approx([.55, .5, .05, 1, 1])]
    # b: no first attempt beats the given program, which is valid
    assert by_k["selection"] == [pytest.approx([.3, .3, 0, 1, 1]), pytest.approx([.45, .3, .15, 1, 1])]
    assert by_k["all"] == [pytest.approx([.35, .35, 0, 1, 1]), pytest.approx([.5, .4, .1, 1, 1])]


def test_the_readings_of_an_answer_follow_their_definitions():
    def turn(t, program, status, reward, counts, cpu=()):
        return {"problem": "f/x", "family": "f", "role": "training", "episode": 0, "turn": t, "program": program,
                "status": status, "reward": reward, "counts": counts, "instances": [{"cpu_s": c} for c in cpu]}
    records = [turn(0, "a\nb\n\nc", "ok", .3, 0, (.1, .1)),
               turn(1, "a\n  b\nx\ny", "ok", .5, 1, (1.0, .5)),  # keeps a and b of the given program
               turn(2, "a\nz", "crash", 0, 1),  # does not take over: turn 1 counts, turn 2 is the last program
               turn(3, "a\nb\nx\ny\nw", "ok", .6, 3, (2.0, 2.0)),  # keeps all of turn 1, half of turn 2
               turn(4, None, "no program", 0, 3),
               turn(5, "q", "late", 0, 3, (2.1, 2.1))]  # against turn 3: turn 4 has no program
    keys = ("before", "gain", "kept", "on_counting", "recovers", "time")
    assert [tuple(x[k] for k in keys) for x in refine.revisions(records[::-1])] == [
        (None, pytest.approx(.2), 2 / 3, None, None, .75 / 2),
        ("ok", None, 1 / 4, None, None, None),
        ("crash", pytest.approx(.1), 1 / 2, 1.0, 1.0, 1.0),
        ("ok", None, None, None, None, None),
        ("no program", None, 0.0, None, 0.0, None)]
    assert refine.kept("a\nb", "b\na") == refine.kept("a\nb", "b") == 1 / 2  # in order, and nothing added counts


def test_a_family_without_a_role_is_in_no_role_s_scope_but_in_the_report():
    records = records_of({("a", "selection"): [[(.2, .3), (.5, .6)], [(.4, .5), (.4, .2)]],
                          ("c", None): [[(.4, .5), (0, 0)], [(0, 0), (.5, .6)]]})  # a census of a family before the draw
    settings = {"run": "g", "tag": "x2", "adapter": "base", "episodes": 2, "turns": 2, "max_tokens": 9, "system": "s"}
    fg = refine.figures(settings, records, 10)
    assert fg["roles"] == {"a": "selection", "c": None}
    assert [fg["scopes"][k]["problems"] for k in ("all", "training", "selection", "c")] == [2, 0, 1, 1]
    assert any(line.split()[:2] == ["c", "-"] for line in refine.report(settings, fg).splitlines())


def test_feedback_is_also_set_against_first_attempts_like_with_like():
    records = records_of({("a", "training"): [[None, (.5, .6)], [(.4, .5), (.4, .2)], [(.6, .8), (0, 0)]]})
    scopes = refine.figures({"episodes": 3, "turns": 2}, records, 10)["scopes"]
    against = scopes["training"]["against"]
    # as reported: the cut-off attempt is one of the three a first attempt is drawn from
    assert [against[1][k]["value"] for k in ("returned", "best_first", "difference")] == pytest.approx(
        [1.9 / 3, .7, 1.9 / 3 - .7], abs=1e-4)
    # like with like: the two episodes that began with a complete answer, against their two first attempts
    assert [x["complete_first"]["problems"] for x in against] == [1, 1]
    assert [against[0]["complete_first"][k]["value"] for k in ("returned", "best_first", "difference")] == \
        pytest.approx([.65, .65, 0])
    assert [against[1]["complete_first"][k]["value"] for k in ("returned", "best_first", "difference")] == \
        pytest.approx([.65, .8, -.15])


class TextRun(engine_fakes.FakeRun):
    def load_tokenizer(self):
        return TextTokenizer()


class CensusScript(Scripted):
    """The episodes' script, recognising a request by the evaluation's seeds of the base model."""

    def __init__(self, problems):
        super().__init__([])
        self.script = {stable_seed("eval", "base", p["id"], e, t): (p["family"], kind) for p in problems
                       for e, kinds in enumerate(SCRIPT[p["family"]]) for t, kind in enumerate(kinds, 1)}


@pytest.fixture(scope="module")
def censused(tmp_path_factory):
    """The census: the base model's evaluation by three episodes of three turns at each of a run's two fixed
    problems."""
    run = TextRun(engine_fakes.real_run_dir(tmp_path_factory.mktemp("refine"), CENSUS))
    served = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "Run", TextRun)
        mp.setattr(evaluate, "revision", lambda name: "rev")
        mp.setattr(evaluate, "run_server", lambda run, overrides, label: None)

        @contextlib.contextmanager
        def serving(server):
            served.append(CensusScript(run.fixed))
            yield served[-1]
        mp.setattr(evaluate, "serving", serving)
        evaluate.run_evaluation(run.dir, ["base"], 3, "0/1", "t3", evaluate.CHUNK, {})
    return run, served


def test_the_census_is_the_base_model_s_evaluation_by_episodes(censused):
    run, served = censused
    settings, records = refine.read(run.dir, "t3", "base")
    assert len(served) == 1 and len(records) == 2 * 3 * 4
    assert (settings["system"], settings["max_tokens"], settings["episodes"], settings["turns"]) == (
        "Be exact.", 4096, 3, 3)
    assert {(r.max_tokens, r.temperature) for r in served[0].requests} == {(4096, 1.0)}
    assert [r["counts"] for r in records if r["turn"] == 3] == [2, 3, 0, 2, 1, 0]
    with pytest.raises(SystemExit, match="has no adapter a@1"):
        refine.read(run.dir, "t3", "a@1")
    with pytest.raises(SystemExit, match="the blind evaluation's"):
        refine.read(run.dir, "blind", "base")


def test_the_report(censused, tmp_path, monkeypatch):
    run, _ = censused
    monkeypatch.chdir(tmp_path)
    text = refine.write_report(run.dir, "t3", "base")
    out = tmp_path / "results" / "real" / "refine" / "t3" / "base"
    assert (out / "report.txt").read_text() == text
    fg = json.loads((out / "figures.json").read_text())
    assert list(fg["scopes"]) == ["all", "training", "selection", "bin-packing", "blackbox"]
    turns = fg["scopes"]["all"]["turns"]
    assert [t["turn"] for t in turns] == [0, 1, 2, 3]
    assert [t["valid"]["value"] for t in turns] == pytest.approx([1, 1 / 6, 2 / 3, 0.5], abs=1e-4)
    assert [t["cut_off"]["value"] for t in turns] == pytest.approx([0, 1 / 6, 2 / 6, 0], abs=1e-4)
    # an episode whose turns all fail returns the given program, and so gains nothing over it
    _, records = refine.read(run.dir, "t3", "base")
    reward = {(r["family"], r["episode"], r["turn"]): r["reward"] for r in records}
    bins = fg["scopes"]["bin-packing"]["turns"][3]
    assert bins["returned"]["value"] == pytest.approx(
        (reward[("bin-packing", 0, 2)] + reward[("bin-packing", 1, 3)] + 0.3) / 3, abs=1e-4)
    assert fg["scopes"]["all"]["turns"][0]["gain"]["value"] == 0.0
    # the readings by turn and what follows a failed answer, over the answers they apply to
    answers = refine.revisions(records)
    assert [t["kept"]["n"] for t in fg["scopes"]["all"]["readings"]] == [
        sum(x["kept"] is not None for x in answers if x["turn"] == t) for t in (1, 2, 3)]
    assert [x["ok"]["n"] for x in fg["scopes"]["all"]["follows"]] == [
        sum(x["before"] == f for x in answers) for f in refine.FAILURES]
    assert "from its family's trivial program, turn 0" in text and "System sentence: Be exact." in text
