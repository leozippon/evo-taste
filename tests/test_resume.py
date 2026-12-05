"""Resume: a member comes back to its last checkpoint exactly, records after it go, and a worker killed at any point
ends where an uninterrupted one does."""

import copy
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from evotaste import cli, config, member as member_module
from evotaste.member import Member
from evotaste.records import append_jsonl, read_jsonl, write_json, write_jsonl_gz
from evotaste.trainer import Sequence
from tests import engine_fakes
from tests.conftest import TINY_PROFILE, make_policy, random_groups


def _fake_run(tmp_path, policy):
    cfg = config.parse({"name": "t", "model": "tiny", "seed": 0, "fixed_seed": 0, "profile": TINY_PROFILE,
                        "training": {"steps": 8, "problems": 3, "lr": 1e-3}, "probes": {"every": 5},
                        "members": [{"id": "p", "seed": 1}]})
    return SimpleNamespace(dir=tmp_path, cfg=cfg, policy=policy)


def _member(run, step, probes=()):
    """Member p as a worker has it in memory after `step` updates."""
    member = Member(run, "p")
    member.state.status, member.state.step, member.state.probes = "active", step, [{"step": s} for s in probes]
    return member


def _assert_same_state(a, b):
    for name in a.lora:
        torch.testing.assert_close(a.lora[name], b.lora[name], rtol=0, atol=0)
    for x, y in zip(a.optimizer["state"].values(), b.optimizer["state"].values()):
        for key in x:
            torch.testing.assert_close(torch.as_tensor(x[key]), torch.as_tensor(y[key]), rtol=0, atol=0)


def test_resume_reproduces_training_state(tmp_path, base_model):
    policy = make_policy(base_model)
    run = _fake_run(tmp_path, policy)
    seqs_a, seqs_b = random_groups(seed=1), random_groups(seed=2)
    member = _member(run, 4)
    member.weights = policy.new_member(seed=1, b_std=0.05)
    policy.update(member.weights, seqs_a, lr=1e-3)
    member.commit()
    uninterrupted = copy.deepcopy(member.weights)
    policy.update(uninterrupted, seqs_b, lr=1e-3)

    # Records written after the checkpoint, as by a worker killed during step 5.
    for t in range(6):
        append_jsonl(member.dir / "history.jsonl", {"step": t, "sequences": 4})
        write_jsonl_gz(member.dir / "rollouts" / f"step_{t:06d}.jsonl.gz", [{"step": t}])
    for s in (0, 4, 5):
        write_jsonl_gz(member.dir / "probes" / f"step_{s:06d}.jsonl.gz", [{"step": s}])
    (member.checkpoint_dir(5).with_name("step_000005.tmp")).mkdir()
    with open(member.dir / "history.jsonl", "a") as f:
        f.write('{"step": 6, "seq')  # a line cut short by the kill

    resumed = Member(run, "p")
    resumed.restore()
    assert resumed.state.step == 4
    assert [r["step"] for r in read_jsonl(resumed.dir / "history.jsonl")] == [0, 1, 2, 3]
    assert sorted(p.name for p in (resumed.dir / "rollouts").iterdir()) == [f"step_{t:06d}.jsonl.gz" for t in range(4)]
    assert sorted(p.name for p in (resumed.dir / "probes").iterdir()) == ["step_000000.jsonl.gz",
                                                                          "step_000004.jsonl.gz"]
    assert [p.name for p in (resumed.dir / "checkpoints").iterdir()] == ["step_000004"]
    policy.update(resumed.weights, seqs_b, lr=1e-3)
    _assert_same_state(resumed.weights, uninterrupted)


def test_a_member_without_a_checkpoint_starts_clean_as_the_base_model(tmp_path, base_model):
    policy = make_policy(base_model)
    run = _fake_run(tmp_path, policy)
    d = tmp_path / "members" / "p"
    append_jsonl(d / "history.jsonl", {"step": 0})
    (d / "checkpoints" / "step_000000.tmp").mkdir(parents=True)
    member = Member(run, "p")
    member.restore()
    assert not (d / "history.jsonl").exists() and not (d / "checkpoints").exists()
    seqs = random_groups(seed=3)
    for mine, base in zip(policy.logprobs(member.weights, seqs), policy.base_logprobs(seqs)):
        assert torch.equal(mine, base)  # B = 0: the member is the base model
    write_json(d / "state.json", {**dataclasses.asdict(member.state), "seed": 99})
    with pytest.raises(RuntimeError, match="started with seed 99"):
        Member(run, "p")


def test_adapter_files_roundtrip(tmp_path, base_model):
    policy = make_policy(base_model)
    w = policy.new_member(seed=3, b_std=0.1)
    policy.save_adapter(w, tmp_path / "a")
    loaded = policy.load_adapter(tmp_path / "a")
    assert all(torch.equal(loaded[k], w.lora[k]) for k in w.lora)
    assert (tmp_path / "a" / "adapter_config.json").exists()
    seqs = [Sequence([1, 2, 3], [4, 5], 1.0)]
    assert torch.equal(policy.logprobs(w, seqs)[0], policy.logprobs(type(w)(loaded), seqs)[0])


def test_light_checkpoints_are_pruned_and_resumable(tmp_path, base_model):
    """Light checkpoints every 3 steps, probe checkpoints at 0 and 5; a kill after step 7 resumes from step 6."""
    policy = make_policy(base_model)
    run = _fake_run(tmp_path, policy)
    member = _member(run, 0, probes=[0])
    member.weights = policy.new_member(seed=1, b_std=0.05)
    member.commit()
    snapshot = None
    for t in range(8):
        policy.update(member.weights, random_groups(seed=10 + t), lr=1e-3)
        append_jsonl(member.dir / "history.jsonl", {"step": t, "sequences": 9})
        write_jsonl_gz(member.dir / "rollouts" / f"step_{t:06d}.jsonl.gz", [{"step": t}])
        member.state.step = t + 1
        if member.state.step == 5:  # a probe step, as finish_probe commits it
            member.state.probes.append({"step": 5})
            member.commit()
            assert sorted(p.name for p in (member.dir / "checkpoints").iterdir()) == ["step_000000", "step_000005"]
        elif member.checkpoint_due(3):
            member.light_checkpoint()
            snapshot = copy.deepcopy(member.weights)
    # the probe steps keep their adapters, only the newest checkpoint its optimizer state; the light one at 3 is gone
    assert sorted(p.name for p in (member.dir / "checkpoints").iterdir()) == ["step_000000", "step_000005",
                                                                              "step_000006"]
    assert [p.parent.name for p in (member.dir / "checkpoints").glob("*/optimizer.pt")] == ["step_000006"]
    # a kill between writing the step-8 checkpoint and committing the state
    policy.save_adapter(member.weights, member.checkpoint_dir(8))

    resumed = Member(run, "p")
    resumed.restore()
    assert resumed.state.step == 6 and [p["step"] for p in resumed.state.probes] == [0, 5]
    assert [r["step"] for r in read_jsonl(resumed.dir / "history.jsonl")] == [0, 1, 2, 3, 4, 5]
    assert sorted(p.name for p in (resumed.dir / "rollouts").iterdir()) == [f"step_{t:06d}.jsonl.gz" for t in range(6)]
    assert sorted(p.name for p in (resumed.dir / "checkpoints").iterdir()) == ["step_000000", "step_000005",
                                                                               "step_000006"]
    seqs = random_groups(seed=99)
    policy.update(resumed.weights, seqs, lr=1e-3)
    policy.update(snapshot, seqs, lr=1e-3)
    _assert_same_state(resumed.weights, snapshot)


def test_resume_refuses_a_lost_optimizer_state(tmp_path, base_model):
    policy = make_policy(base_model)
    run = _fake_run(tmp_path, policy)
    member = _member(run, 5)
    member.weights = policy.new_member(seed=1, b_std=0.05)
    policy.update(member.weights, random_groups(seed=1), lr=1e-3)
    member.commit()
    append_jsonl(member.dir / "history.jsonl", {"step": 2, "sequences": 9})
    (member.checkpoint_dir(5) / "optimizer.pt").unlink()
    with pytest.raises(RuntimeError, match="optimizer.pt is missing"):
        Member(run, "p").restore()
    (member.dir / "history.jsonl").write_text('{"step": 2, "sequences": 0}\n')  # no update yet
    resumed = Member(run, "p")
    resumed.restore()
    assert resumed.weights.optimizer is None


def test_oom_retry_bound(monkeypatch):
    monkeypatch.setattr(member_module, "OOM_WAIT_S", 0)
    monkeypatch.setattr(member_module, "gpu_processes", lambda: "")
    released = []
    policy = SimpleNamespace(release_memory=lambda: released.append(1))
    calls = []

    def flaky(failures):
        def fn():
            calls.append(1)
            if len(calls) <= failures:
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return "done"
        return fn

    assert member_module.retry_on_oom(policy, "m0 step 3 update", flaky(3)) == "done"
    assert len(calls) == 4 and len(released) == 3
    calls.clear()
    with pytest.raises(torch.OutOfMemoryError):
        member_module.retry_on_oom(policy, "m0 step 3 update", flaky(100))
    assert len(calls) == member_module.OOM_ATTEMPTS


@pytest.mark.parametrize("where", ["after_backward", "inside_step"])
def test_update_retried_after_oom_is_the_uninterrupted_update(base_model, monkeypatch, where):
    """An OOM after the gradients were accumulated, or halfway through the optimizer step, leaves no trace."""
    monkeypatch.setattr(member_module, "OOM_WAIT_S", 0)
    monkeypatch.setattr(member_module, "gpu_processes", lambda: "")
    policy = make_policy(base_model)
    start = policy.new_member(seed=7, b_std=0.05)
    policy.update(start, random_groups(seed=1), lr=1e-3)  # with optimizer state
    seqs = random_groups(seed=2)
    reference = copy.deepcopy(start)
    policy.update(reference, seqs, lr=1e-3)

    failed = []
    if where == "after_backward":
        real = policy._step

        def fail_then_step(member, opt):
            if not failed:
                failed.append(1)
                raise torch.OutOfMemoryError("CUDA out of memory")
            return real(member, opt)
        monkeypatch.setattr(policy, "_step", fail_then_step)
    else:
        real_step = torch.optim.AdamW.step

        def step_then_fail(self, *a, **k):
            out = real_step(self, *a, **k)  # parameters already changed
            if not failed:
                failed.append(1)
                raise torch.OutOfMemoryError("CUDA out of memory")
            return out
        monkeypatch.setattr(torch.optim.AdamW, "step", step_then_fail)
    member_module.retry_on_oom(policy, "m0 update", lambda: policy.update(start, seqs, lr=1e-3))
    assert failed
    _assert_same_state(start, reference)


# -- a worker killed and started again -----------------------------------------------------------------------------

MEMBERS = [{"id": "a", "seed": 1}, {"id": "b", "seed": 2, "role": "baseline", "overrides": {"lr": 5e-4, "rollouts": 6}}]


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory, base_model):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(member_module, "score_attempts", engine_fakes.stub_scores)
        tmp_path = tmp_path_factory.mktemp("whole")
        run = engine_fakes.advance(engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS), base_model, tmp_path / "shm",
                                   ["a", "b"], checkpoint_every=1)
        return engine_fakes.outcome(run.dir), run.sampler.calls


def _records(gz: bytes) -> list:
    import gzip
    import json

    return [json.loads(line) for line in gzip.decompress(gz).decode().splitlines()]


def test_a_run_leaves_what_its_config_says(uninterrupted):
    out, calls = uninterrupted
    assert calls == 7  # probes at steps 0, 2 and 4, four steps
    for m, rollouts in (("a", 4), ("b", 6)):  # the same three problems a step, each member's own attempts at them
        assert out[m]["state"]["status"] == "done" and out[m]["state"]["step"] == 4
        assert out[m]["state"]["failure"] is None
        assert [p["step"] for p in out[m]["state"]["probes"]] == [0, 2, 4]
        assert [h["step"] for h in out[m]["history"]] == [0, 1, 2, 3] and all(
            h["problems"] == 3 for h in out[m]["history"])
        assert len(_records(out[m]["files"]["rollouts/step_000003.jsonl.gz"])) == 3 * rollouts
        files = sorted(out[m]["files"])
        assert [f for f in files if f.endswith("optimizer.pt")] == ["checkpoints/step_000004/optimizer.pt"]
        assert sorted({f.split("/")[1] for f in files if f.startswith("checkpoints/")}) == [
            "step_000000", "step_000002", "step_000004"]
    assert set(out["a"]["state"]["probes"][0]["score_by_role"]) == {"training", "selection"}


@pytest.mark.parametrize("fail_at", range(1, 8))
def test_a_worker_killed_at_any_generation_resumes_to_the_same_end(uninterrupted, tmp_path, base_model, monkeypatch,
                                                                    fail_at):
    monkeypatch.setattr(member_module, "score_attempts", engine_fakes.stub_scores)
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS)
    with pytest.raises(RuntimeError, match="killed"):
        engine_fakes.advance(run_dir, base_model, tmp_path / "shm1", ["a", "b"], fail_at, checkpoint_every=1)
    engine_fakes.advance(run_dir, base_model, tmp_path / "shm2", ["a", "b"], checkpoint_every=1)
    assert engine_fakes.outcome(run_dir) == uninterrupted[0]


def test_revision_keeps_the_diff_of_uncommitted_code(tmp_path, monkeypatch, caplog):
    import subprocess

    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / "a.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "a.py"], check=True)
    subprocess.run(["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "a"], check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert cli.revision("r") == head and not (tmp_path / "logs").exists()
    (tmp_path / "a.py").write_text("x = 2\n")
    with caplog.at_level("INFO"):
        assert cli.revision("r") == head + "-dirty"
    assert "working tree dirty" in caplog.text and "a.py" in caplog.text
    patch = next((tmp_path / "logs" / "r").glob("uncommitted-*.patch"))
    assert b"+x = 2" in patch.read_bytes() and patch.name[12:24] in caplog.text
