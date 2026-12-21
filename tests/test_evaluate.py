"""Evaluation by episodes on a run's fixed problems: the grid of a tag, its shards, a kill and the resume, the summary
by role, and a tag under other settings refused."""

import contextlib
import dataclasses

import pytest

from evotaste import episode, evaluate, stages
from evotaste.records import read_json
from tests import engine_fakes
from tests.conftest import make_policy

MEMBERS = [{"id": "a", "seed": 1}, {"id": "b", "seed": 2}]
TURNS = engine_fakes.EPISODE["turns"]


@pytest.fixture(scope="module")
def trained(tmp_path_factory, base_model):
    """A run of two members trained for two steps with the stub scorer, probed at steps 0 and 2, adapters kept at 2."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(episode, "score_attempts", engine_fakes.stub_scores)
        tmp_path = tmp_path_factory.mktemp("eval")
        run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS, steps=2)
        engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
        return run_dir


@pytest.fixture
def evaluator(trained, tmp_path, monkeypatch, base_model):
    """evaluate.evaluate on the trained run with stand-ins for the tokenizer, the scorer and the server; the sampler
    it serves dies at its `fail_at`-th generation."""
    monkeypatch.setattr(episode, "score_attempts", engine_fakes.stub_scores)
    monkeypatch.setattr(evaluate, "Run", engine_fakes.FakeRun)
    monkeypatch.setattr(evaluate, "run_server", lambda run, overrides, label: None)
    monkeypatch.setattr(evaluate, "revision", lambda name: "rev")
    samplers = []

    @contextlib.contextmanager
    def serving(server, name):
        samplers.append(engine_fakes.KilledSampler(make_policy(base_model), tmp_path / "shm", serving.fail_at))
        yield samplers[-1]
    serving.fail_at = None
    monkeypatch.setattr(evaluate, "serving", serving)

    def run(adapters="base,a@2,b@2", episodes=2, shard="0/1", tag=None, chunk=2):
        evaluate.run_evaluation(trained, adapters.split(","), episodes, shard, tag, chunk, {})
        return evaluate.tag_dir(trained, tag or f"x{episodes}")
    return run, serving, samplers


def grid(records):
    return sorted((r["adapter"], r["problem"], r["episode"], r["turn"]) for r in records)


def test_shards_make_the_grid_once_and_the_summary_is_by_role(evaluator, trained):
    run, _, _ = evaluator
    out = run(shard="0/2", tag="sharded")
    assert not (out / "summary.json").exists() and stages.todo(out) == [1, 3, 5]  # 3 adapters x 4 problems, chunks of 2
    run(shard="1/2", tag="sharded")
    summary, records = evaluate.read(trained, "sharded")
    fixed = [p["id"] for p in engine_fakes.FakeRun(trained).fixed]
    assert grid(records) == sorted((a, p, e, t) for a in ("base", "a@2", "b@2") for p in fixed for e in range(2)
                                   for t in range(TURNS + 1))
    # a turn's seed is the adapter's content, the problem, the episode and the turn: one process makes the same records
    # as two shards
    whole = run(tag="whole")
    assert stages.read_stage(whole, read_json(whole / "manifest.json")["settings"]) == records
    by = summary["adapters"]
    assert list(by) == ["base", "a@2", "b@2"] and by["base"]["adapter_sha256"] is None
    assert by["a@2"]["adapter_sha256"] != by["b@2"]["adapter_sha256"] and by["a@2"]["episodes"] == 8
    assert set(by["a@2"]["score_by_role"]) == set(by["a@2"]["valid_by_role"]) == {"training", "selection"}
    mine = episode.returned([r for r in records if r["adapter"] == "a@2"])  # one program per episode
    assert len(mine) == 8 and by["a@2"]["score"] == pytest.approx(sum(r["reward"] for r in mine) / 8)
    assert by["a@2"]["valid_by_role"]["selection"] == pytest.approx(
        sum(r["valid"] for r in mine if r["role"] == "selection") / 4)
    # the manifest holds the episode's settings, the system sentence and the words included
    assert (summary["episodes"], summary["scoring"]) == (2, evaluate.SCORING)
    assert summary["episode"] == {**engine_fakes.EPISODE, "texts": episode.TEXTS}


def test_a_killed_evaluation_resumes_and_makes_only_what_is_missing(evaluator, trained):
    run, serving, samplers = evaluator
    # chunk 2 starts once chunk 0 has played its turns, so chunk 0's are among the first 2 * TURNS generations: dying
    # at the next one leaves chunk 0 written and the dying chunk not
    serving.fail_at = 2 * TURNS + 1
    with pytest.raises(RuntimeError, match="killed"):
        run(tag="killed")
    out = evaluate.tag_dir(trained, "killed")
    left = stages.todo(out)
    assert 0 < len(left) < 6 and not (out / "summary.json").exists()
    with pytest.raises(SystemExit, match="not a complete evaluation"):
        evaluate.read(trained, "killed")
    serving.fail_at = None
    run(tag="killed")
    assert samplers[-1].calls == len(left) * TURNS  # a chunk holds one adapter's episodes, played turn by turn
    # and serves only the adapters the missing chunks need (four problems per adapter, two per chunk)
    assert {v.rsplit("@", 1)[0] for v in samplers[-1].versions} == {("base", "a@2", "b@2")[c // 2] for c in left} - {
        "base"}
    assert evaluate.read(trained, "killed")[1] == evaluate.read(trained, "whole")[1]
    run(tag="killed")  # complete: nothing is served again
    assert len(samplers) == 2


def test_a_tag_is_one_grid_and_labels_name_kept_adapters(evaluator, trained, monkeypatch):
    run, _, samplers = evaluator
    for change in ({"episodes": 3}, {"adapters": "base,a@2"}, {"chunk": 4}):
        with pytest.raises(SystemExit, match="other settings|recorded"):
            run(tag="whole", **change)

    class OtherSentence(engine_fakes.FakeRun):  # the same run under another system sentence
        def __init__(self, run_dir):
            super().__init__(run_dir)
            self.cfg = dataclasses.replace(self.cfg, episode=dataclasses.replace(self.cfg.episode, system="Be brief."))
    monkeypatch.setattr(evaluate, "Run", OtherSentence)
    with pytest.raises(SystemExit, match="other settings .episode differ"):
        run(tag="whole")
    monkeypatch.setattr(evaluate, "Run", engine_fakes.FakeRun)
    assert not samplers  # refused before any server
    run_obj = engine_fakes.FakeRun(trained)
    assert evaluate.expand_adapters(run_obj, ["base", "population@2", "a@2"]) == ["base", "a@2", "b@2"]
    assert evaluate.resolve_adapter(run_obj, "base") is None
    assert evaluate.resolve_adapter(run_obj, "a") == evaluate.resolve_adapter(run_obj, "a@2")  # its last kept one
    with pytest.raises(SystemExit, match="adapters are kept at the steps training.keep names"):
        evaluate.resolve_adapter(run_obj, "a@1")
    with pytest.raises(KeyError):
        evaluate.resolve_adapter(run_obj, "nobody@2")
    with pytest.raises(SystemExit, match="the blind evaluation's"):
        run(tag="blind")
    # records of another scoring version are never read as these
    monkeypatch.setattr(evaluate, "SCORING", evaluate.SCORING + 1)
    with pytest.raises(SystemExit, match="scoring version"):
        evaluate.read(trained, "whole")


def test_the_population_at_a_step_is_every_member_s_last_kept_adapter_by_then(tmp_path, base_model, monkeypatch):
    """A member that failed earlier takes part with what it has; one that has nothing yet stops the command."""
    from tests.test_failure import faulty

    monkeypatch.setattr(episode, "score_attempts", engine_fakes.stub_scores)
    members = [*MEMBERS, {"id": "w", "seed": 3, "role": "baseline"}]
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", members)
    faulty(monkeypatch, "b", 3, times=99)  # b fails at step 3, after its adapter of step 2 is kept
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
    run = engine_fakes.FakeRun(run_dir)
    with pytest.raises(SystemExit, match="no kept adapter of w yet"):
        evaluate.expand_adapters(run, ["population@4"])
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm2", ["w"])
    assert evaluate.expand_adapters(run, ["base", "population@4"]) == ["base", "a@4", "b@2", "w@4"]
    assert evaluate.expand_adapters(run, ["population@3", "a@2"]) == ["a@2", "b@2", "w@2"]  # baselines included
    with pytest.raises(SystemExit, match="no kept adapter of a, b, w yet"):  # none at step 0: it is the base model
        evaluate.expand_adapters(run, ["population@1"])
    assert evaluate.resolve_adapter(run, "b").name == "step_000002"  # its last kept adapter, not where it stopped
    with pytest.raises(SystemExit, match="no kept adapter"):
        evaluate.resolve_adapter(run, "b@3")
