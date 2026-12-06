"""The failure rule: a member whose probe score on the training families is below half the base model's at two
consecutive probes has failed, and so has one whose step cannot be made twice in a row. A failed member stops, is
recorded with the step and the reason, keeps its adapters, and the worker goes on with the others. The supervisor's
side of failure is in tests/test_scripts.py."""

from pathlib import Path

import pytest
import torch

from evotaste import member as member_module
from evotaste.member import ConsistencyError, Member
from evotaste.records import read_json, read_jsonl
from evotaste.trainer import NonFiniteError, Sequence
from tests import engine_fakes
from tests.conftest import TINY_PROFILE, make_policy, random_groups

MEMBERS = [{"id": "a", "seed": 1}, {"id": "b", "seed": 2}]


@pytest.fixture(autouse=True)
def stub_scorer(monkeypatch):
    monkeypatch.setattr(member_module, "score_attempts", engine_fakes.stub_scores)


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
        kept = sorted(p.name for p in (run_dir / "members" / m / "checkpoints").iterdir())
        assert kept == ["step_000000", "step_000002"]  # with the adapters of both probes
    calls = run.sampler.calls
    assert calls == 4  # the probes at steps 0 and 2 and two steps: nothing after the failure
    again = engine_fakes.advance(run_dir, base_model, tmp_path / "shm2", ["a", "b"])  # a restart leaves them stopped
    assert again.sampler.calls == 0 and state(run_dir, "a")["status"] == "failed"


def test_one_probe_below_half_is_not_a_failure(tmp_path, base_model, monkeypatch):
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS, steps=4, base_training=0.2)
    real = member_module.summarize

    def low_at_step_2_only(records):  # a's probe at step 2 collapses, and recovers at step 4
        out = real(records)
        if records[0].get("step") == 2 and "weight" not in records[0]:
            out["score_by_role"] = {**out["score_by_role"], "training": 0.01}
        return out
    monkeypatch.setattr(member_module, "summarize", low_at_step_2_only)
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])
    for m in ("a", "b"):
        s = state(run_dir, m)
        assert s["status"] == "done" and s["failure"] is None and s["probes"][1]["score_by_role"]["training"] == 0.01


def faulty(monkeypatch, member, step, times, error=ConsistencyError("trainer and sampler disagree")):
    """Make `member`'s update at `step` raise `error` the first `times` times it is tried."""
    real, tried = Member.consistency_check, []

    def check(self, seqs, sampler_lps, rollouts):
        if (self.id, self.state.step) == (member, step) and len(tried) < times:
            tried.append(self.version)
            raise error
        return real(self, seqs, sampler_lps, rollouts)
    monkeypatch.setattr(Member, "consistency_check", check)
    return tried


@pytest.fixture(scope="module")
def unperturbed(tmp_path_factory, base_model):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(member_module, "score_attempts", engine_fakes.stub_scores)
        tmp_path = tmp_path_factory.mktemp("plain")
        run = engine_fakes.advance(engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS), base_model, tmp_path / "shm",
                                   ["a", "b"])
        return engine_fakes.outcome(run.dir), run.sampler.calls


@pytest.mark.parametrize("overlap", [False, True])
def test_a_step_that_fails_once_is_tried_again_on_a_fresh_adapter_and_fresh_attempts(unperturbed, tmp_path, base_model,
                                                                                    monkeypatch, overlap):
    profile = {**TINY_PROFILE, "cards": 2} if overlap else TINY_PROFILE
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS, profile=profile)
    tried = faulty(monkeypatch, "b", 1, times=1)
    run = engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"], overlap=overlap)
    assert len(tried) == 1 and tried[0] != run.sampler.requests[-1].model  # republished before the second try
    got = engine_fakes.outcome(run_dir)
    # the retry draws the same attempts with the same seeds: the run ends as one in which nothing went wrong
    assert got == unperturbed[0]
    assert state(run_dir, "b")["status"] == "done"
    if not overlap:  # two more generations: b's second try at step 1, and its probe at step 2 after a's; then the
        assert run.sampler.calls == unperturbed[1] + 2  # two step together again


# every 1: the step b fails at is committed already, and its checkpoint is kept; every 2: it is written as b fails
@pytest.mark.parametrize("overlap, every", [(False, 1), (True, 1), (False, 2)])
@pytest.mark.parametrize("error", [ConsistencyError("trainer and sampler disagree"), NonFiniteError("the loss is nan")])
def test_a_step_that_fails_twice_fails_the_member_and_the_others_go_on(unperturbed, tmp_path, base_model, monkeypatch,
                                                                       overlap, every, error):
    profile = {**TINY_PROFILE, "cards": 2} if overlap else TINY_PROFILE
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS, profile=profile)
    tried = faulty(monkeypatch, "b", 1, times=99, error=error)
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"], overlap=overlap, checkpoint_every=every)
    assert len(tried) == 2 and tried[0] != tried[1]
    b = state(run_dir, "b")
    assert b["status"] == "failed" and b["step"] == 1 and b["failure"]["step"] == 1
    assert "could not be made twice" in b["failure"]["reason"] and type(error).__name__ in b["failure"]["reason"]
    assert [p["step"] for p in b["probes"]] == [0]  # its last kept adapter is the step-0 probe's
    assert [h["step"] for h in read_jsonl(run_dir / "members" / "b" / "history.jsonl")] == [0]
    kept = sorted(p.name for p in (run_dir / "members" / "b" / "checkpoints").iterdir())
    assert kept == ["step_000000", "step_000001"]  # and the state it stopped in, from which nothing continues
    assert (run_dir / "members" / "b" / "checkpoints" / "step_000001" / "optimizer.pt").exists()
    got = engine_fakes.outcome(run_dir)
    assert got["a"] == unperturbed[0]["a"]  # the other member is untouched by it
    again = engine_fakes.advance(run_dir, base_model, tmp_path / "shm2", ["a", "b"], overlap=overlap)
    assert again.sampler.calls == 0  # nothing restarts a failed member


def test_a_member_that_fails_keeps_its_committed_checkpoint_so_that_no_kill_can_strand_the_run(tmp_path, base_model,
                                                                                                  monkeypatch):
    """With a checkpoint at every step the step a member fails at is the committed one, and its checkpoint holds the
    very weights the member has. Recording the failure must not touch it: a kill between removing it and replacing
    it would leave every restart with "optimizer.pt is missing", for the member and for the whole list."""
    import shutil

    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS)
    tried = faulty(monkeypatch, "b", 1, times=99)
    committed = run_dir / "members" / "b" / "checkpoints" / "step_000001"
    real = shutil.rmtree

    def rmtree(path, *args, **kw):  # the kill, at the worst moment: the committed checkpoint just removed
        real(path, *args, **kw)
        if Path(path) == committed and len(tried) == 2:
            raise KeyboardInterrupt
    monkeypatch.setattr(member_module.shutil, "rmtree", rmtree)
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm", ["a", "b"])  # no kill: nothing removes it
    monkeypatch.setattr(member_module.shutil, "rmtree", real)
    assert state(run_dir, "b")["status"] == "failed" and state(run_dir, "b")["step"] == 1
    assert sorted(p.name for p in committed.iterdir()) == ["adapter_config.json", "adapter_model.safetensors",
                                                           "optimizer.pt"]
    # and a kill before the state is written leaves a run that resumes: b tries its step again, and fails again
    real_write = member_module.write_json
    run_dir = engine_fakes.stub_run_dir(tmp_path / "again", "r", MEMBERS)
    tried.clear()

    def killed(path, data):
        if isinstance(data, dict) and data.get("status") == "failed":
            raise KeyboardInterrupt
        real_write(path, data)
    monkeypatch.setattr(member_module, "write_json", killed)
    with pytest.raises(KeyboardInterrupt):
        engine_fakes.advance(run_dir, base_model, tmp_path / "shm2", ["a", "b"])
    monkeypatch.setattr(member_module, "write_json", real_write)
    assert state(run_dir, "b")["status"] == "active" and state(run_dir, "b")["step"] == 1
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm3", ["a", "b"])
    assert state(run_dir, "b")["status"] == "failed" and state(run_dir, "a")["status"] == "done"
    # any other second commit of a step is a bug, and says so
    live = engine_fakes.FakeRun(run_dir)
    live.policy = make_policy(base_model)
    member = Member(live, "a")
    member.weights = live.policy.new_member(seed=1)
    with pytest.raises(RuntimeError, match="step 4 of a is committed already"):
        member.commit()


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
