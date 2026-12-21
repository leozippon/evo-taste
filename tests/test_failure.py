"""The failure rule: a member whose probe score on the training families is below half the base model's at two
consecutive probes has failed, and so has one whose step cannot be made twice in a row. A failed member stops, is
recorded with the step and the reason, and keeps its adapters; the other members' processes are untouched by it."""

import pytest
import torch

from evotaste import episode
from evotaste import member as member_module
from evotaste.member import ConsistencyError, Member
from evotaste.records import read_json, read_jsonl
from evotaste.trainer import NonFiniteError, Sequence
from tests import engine_fakes
from tests.conftest import make_policy, random_groups

MEMBERS = [{"id": "a", "seed": 1}, {"id": "b", "seed": 2}]
TURNS = engine_fakes.EPISODE["turns"]  # generations of a step or a probe


@pytest.fixture(autouse=True)
def stub_scorer(monkeypatch):
    monkeypatch.setattr(episode, "score_attempts", engine_fakes.stub_scores)


def state(run_dir, member):
    return read_json(run_dir / "members" / member / "state.json")


def test_a_member_below_half_the_base_model_at_two_consecutive_probes_has_failed(tmp_path, base_model):
    # a base model that scores 2.0 on the training families: every probe of every member is below half of it
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS, steps=6, base_training=2.0)
    run = engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
    for m in ("a", "b"):
        s = state(run_dir, m)
        assert s["status"] == "failed" and s["step"] == 2 and [p["step"] for p in s["probes"]] == [0, 2]
        assert s["failure"]["step"] == 2 and "below half the base model's (1.000) at steps 0 and 2" in s["failure"][
            "reason"]
        assert [h["step"] for h in read_jsonl(run_dir / "members" / m / "history.jsonl")] == [0, 1]  # it stopped
        for d in ("checkpoints", "adapters"):  # its committed step's checkpoint, and the adapter kept at step 2
            assert sorted(p.name for p in (run_dir / "members" / m / d).iterdir()) == ["step_000002"]
    assert run.sampler.calls == 2 * 4 * TURNS  # each: the probes at steps 0 and 2 and two steps, nothing after
    again = engine_fakes.advance(run_dir, base_model, tmp_path / "shm2", ["a", "b"])  # a restart leaves them stopped
    assert again.sampler.calls == 0 and state(run_dir, "a")["status"] == "failed"


def test_one_probe_below_half_is_not_a_failure(tmp_path, base_model, monkeypatch):
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS, steps=4, base_training=0.2)
    real = episode.summary

    def low_at_step_2_only(records):  # the probe at step 2 collapses, and recovers at step 4
        out = real(records)
        if records[0].get("step") == 2 and "weight" not in records[0]:
            out["score_by_role"] = {**out["score_by_role"], "training": 0.01}
        return out
    monkeypatch.setattr(episode, "summary", low_at_step_2_only)
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
    for m in ("a", "b"):
        s = state(run_dir, m)
        assert s["status"] == "done" and s["failure"] is None and s["probes"][1]["score_by_role"]["training"] == 0.01


def faulty(monkeypatch, member, step, times, error=ConsistencyError("trainer and sampler disagree")):
    """Make `member`'s update at `step` raise `error` the first `times` times it is tried."""
    real, tried = Member.consistency_check, []

    def check(self, seqs, sampler_lps, rows):
        if (self.id, self.state.step) == (member, step) and len(tried) < times:
            tried.append(self.version)
            raise error
        return real(self, seqs, sampler_lps, rows)
    monkeypatch.setattr(Member, "consistency_check", check)
    return tried


@pytest.fixture(scope="module")
def unperturbed(tmp_path_factory, base_model):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(episode, "score_attempts", engine_fakes.stub_scores)
        tmp_path = tmp_path_factory.mktemp("plain")
        run = engine_fakes.advance(engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS), base_model, tmp_path / "shm",
                                   ["a", "b"])
        return engine_fakes.outcome(run.dir), run.sampler.calls


def test_a_step_that_fails_once_is_tried_again_on_a_fresh_adapter_and_fresh_episodes(unperturbed, tmp_path, base_model,
                                                                                    monkeypatch):
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS)
    tried = faulty(monkeypatch, "b", 1, times=1)
    run = engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
    assert len(tried) == 1 and tried[0] != run.sampler.requests[-1].model  # republished before the second try
    got = engine_fakes.outcome(run_dir)
    # the retry plays the same episodes with the same seeds: the run ends as one in which nothing went wrong
    assert got == unperturbed[0]
    assert state(run_dir, "b")["status"] == "done"
    assert run.sampler.calls == unperturbed[1] + TURNS  # b's step 1 played once more


@pytest.mark.parametrize("error", [ConsistencyError("trainer and sampler disagree"), NonFiniteError("the loss is nan")])
def test_a_step_that_fails_twice_fails_the_member_and_the_others_go_on(unperturbed, tmp_path, base_model, monkeypatch,
                                                                       error):
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS)
    tried = faulty(monkeypatch, "b", 1, times=99, error=error)
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
    assert len(tried) == 2 and tried[0] != tried[1]
    b = state(run_dir, "b")
    assert b["status"] == "failed" and b["step"] == 1 and b["failure"]["step"] == 1
    assert "could not be made twice" in b["failure"]["reason"] and type(error).__name__ in b["failure"]["reason"]
    assert [p["step"] for p in b["probes"]] == [0]
    assert [h["step"] for h in read_jsonl(run_dir / "members" / "b" / "history.jsonl")] == [0]
    # the checkpoint of the step it stopped at, from which nothing continues, and no kept adapter yet
    assert b["checkpoint"]["optimizer_sha256"] is not None and not (run_dir / "members" / "b" / "adapters").exists()
    assert sorted(p.name for p in (run_dir / "members" / "b" / "checkpoints").iterdir()) == ["step_000001"]
    got = engine_fakes.outcome(run_dir)
    assert got["a"] == unperturbed[0]["a"]  # the other member is untouched by it
    again = engine_fakes.advance(run_dir, base_model, tmp_path / "shm2", ["a", "b"])
    assert again.sampler.calls == 0  # nothing restarts a failed member


def test_a_kill_before_the_failure_is_recorded_leaves_a_member_that_fails_again(tmp_path, base_model, monkeypatch):
    """Recording a failure writes the state only: the committed step keeps its checkpoint, so a kill before the
    state is written leaves a member that resumes, tries its step again, and fails again."""
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS)
    faulty(monkeypatch, "b", 1, times=99)
    real_write = member_module.write_json

    def killed(path, data):
        if isinstance(data, dict) and data.get("status") == "failed":
            raise KeyboardInterrupt
        real_write(path, data)
    monkeypatch.setattr(member_module, "write_json", killed)
    with pytest.raises(KeyboardInterrupt):
        engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
    monkeypatch.setattr(member_module, "write_json", real_write)
    assert state(run_dir, "b")["status"] == "active" and state(run_dir, "b")["step"] == 1
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm2", ["a", "b"])
    assert state(run_dir, "b")["status"] == "failed" and state(run_dir, "a")["status"] == "done"


def test_an_update_that_is_not_finite_changes_nothing_and_says_so(base_model):
    policy = make_policy(base_model)
    member = policy.new_member(seed=3, b_std=0.05)
    policy.update(member, random_groups(seed=1), lr=1e-3)
    before = {k: v.clone() for k, v in member.lora.items()}
    state_before = {k: {n: torch.as_tensor(t).clone() for n, t in v.items()}
                    for k, v in member.optimizer["state"].items()}
    seqs = [Sequence([1, 2, 3], [4, 5], float("inf")), Sequence([1, 2, 3], [6], 1.0)]
    with pytest.raises(NonFiniteError, match="loss"):
        policy.update(member, seqs, lr=1e-3)
    seqs = random_groups(seed=2)
    seqs[0].weight = 1e38  # a finite loss whose gradient overflows
    with pytest.raises(NonFiniteError):
        policy.update(member, seqs, lr=1e-3)
    assert all(torch.equal(before[k], member.lora[k]) for k in before)
    for k, v in member.optimizer["state"].items():
        assert all(torch.equal(torch.as_tensor(v[n]), state_before[k][n]) for n in v)
