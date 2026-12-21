"""The refinement census: its figures against as many independent first attempts, the blind refusal, and a whole
census and its report with a stand-in model and the real sandbox."""

import contextlib
import json
import types

import pytest

from evotaste import episode, open_tasks, refine
from evotaste.seeds import stable_seed
from tests import engine_fakes
from tests.test_episode import SCRIPT, Scripted, TextTokenizer


def records_of(script: dict) -> list[dict]:
    """Records from a script: by (family, role), per episode its answers' (practice score, hidden reward), None for
    one cut off; turn 0 is the given program (0.3, 0.3), and a reward above 0 is a valid program."""
    out = []
    for (f, role), episodes in script.items():
        for e, turns in enumerate(episodes):
            scores = []
            for t, turn in enumerate([(.3, .3), *turns]):
                p, r = turn or (0, 0)
                scores.append(p)
                out.append({"problem": f"{f}/x", "family": f, "role": role, "episode": e, "turn": t,
                            "practice": {"reward": p}, "reward": r, "valid": r > 0,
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
                                          "keep": [1], "length": {"free": 6, "slope": 0.25}},
            "probes": {"every": 1, "max_tokens": 12}, "members": [{"id": "a", "seed": 1}]}
    run_dir = engine_fakes.write_run(tmp_path, data, [engine_fakes.stub_problem("tsp/x", "tsp")], [])
    no_server(monkeypatch, [])
    with pytest.raises(open_tasks.Blind):
        refine.census(engine_fakes.FakeRun(run_dir), refine.stage_dir(run_dir, "t"), "base", 2, 1, {})
    assert not refine.stage_dir(run_dir, "t").exists()


class TextRun(engine_fakes.FakeRun):
    def load_tokenizer(self):
        return TextTokenizer()


class CensusScript(Scripted):
    """The episodes' script, recognising a request by the census's seeds."""

    def __init__(self, probed):
        super().__init__([])
        self.script = {stable_seed("episode", "base", p["id"], e, t): (p["family"], kind) for p in probed
                       for e, kinds in enumerate(SCRIPT[p["family"]]) for t, kind in enumerate(kinds, 1)}


@pytest.fixture(scope="module")
def censused(tmp_path_factory):
    """A census of three episodes of three turns at each of a run's two probe problems."""
    run = TextRun(engine_fakes.real_run_dir(tmp_path_factory.mktemp("refine")))
    served = []
    with pytest.MonkeyPatch.context() as mp:
        no_server(mp, served, lambda: CensusScript(run.probed))
        refine.census(run, refine.stage_dir(run.dir, "t3"), "base", 3, 3, {}, system="Be exact.", max_tokens=4096)
    return run, served


def test_a_census_plays_the_episodes_and_resumes(censused, monkeypatch):
    run, served = censused
    settings, records = refine.read(run.dir, "t3")
    assert len(served) == 1 and len(records) == 2 * 3 * 4
    assert (settings["system"], settings["max_tokens"], settings["texts"]) == ("Be exact.", 4096, episode.TEXTS)
    assert {(r.max_tokens, r.temperature) for r in served[0].requests} == {(4096, 1.0)}
    assert [r["counts"] for r in records if r["turn"] == 3] == [2, 3, 0, 2, 1, 0]
    # a complete census is not made again, and its tag is one census
    served.clear()
    no_server(monkeypatch, served)
    refine.census(run, refine.stage_dir(run.dir, "t3"), "base", 3, 3, {}, system="Be exact.", max_tokens=4096)
    for other in ({"system": "Be brief.", "max_tokens": 4096}, {"system": "Be exact.", "max_tokens": 6144}):
        with pytest.raises(SystemExit, match="other settings"):
            refine.census(run, refine.stage_dir(run.dir, "t3"), "base", 3, 3, {}, **other)


def test_the_report(censused, tmp_path, monkeypatch):
    run, _ = censused
    monkeypatch.chdir(tmp_path)
    text = refine.write_report(run.dir, "t3")
    out = tmp_path / "results" / "real" / "refine" / "t3"
    assert (out / "report.txt").read_text() == text
    fg = json.loads((out / "figures.json").read_text())
    assert list(fg["scopes"]) == ["all", "training", "selection", "bin-packing", "blackbox"]
    turns = fg["scopes"]["all"]["turns"]
    assert [t["turn"] for t in turns] == [0, 1, 2, 3]
    assert [t["valid"]["value"] for t in turns] == pytest.approx([1, 1 / 6, 2 / 3, 0.5], abs=1e-4)
    assert [t["cut_off"]["value"] for t in turns] == pytest.approx([0, 1 / 6, 2 / 6, 0], abs=1e-4)
    # an episode whose turns all fail returns the given program, and so gains nothing over it
    _, records = refine.read(run.dir, "t3")
    reward = {(r["family"], r["episode"], r["turn"]): r["reward"] for r in records}
    bins = fg["scopes"]["bin-packing"]["turns"][3]
    assert bins["returned"]["value"] == pytest.approx(
        (reward[("bin-packing", 0, 2)] + reward[("bin-packing", 1, 3)] + 0.3) / 3, abs=1e-4)
    assert fg["scopes"]["all"]["turns"][0]["gain"]["value"] == 0.0
    assert "from its family's trivial program, turn 0" in text and "System sentence: Be exact." in text
