"""Resume: a member's process killed at any point, at a generation, before any write or in the middle of one, ends
as an uninterrupted one does, file by file; of two processes on one member exactly one goes on; a state or a
checkpoint that is not what was committed is refused."""

import errno
import json
import os
import time
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from evotaste import cli, episode, member as member_module, records, worker
from evotaste.member import Member
from evotaste.records import read_json, write_json
from evotaste.trainer import Sequence
from tests import engine_fakes
from tests.conftest import make_policy

MEMBERS = [{"id": "a", "seed": 1}, {"id": "b", "seed": 2, "role": "baseline", "overrides": {"lr": 5e-4}}]
TURNS = engine_fakes.EPISODE["turns"]  # generations of a step or a probe


class Killed(BaseException):
    """The process dies here (nothing catches it, as nothing catches a SIGKILL)."""


@pytest.fixture(autouse=True)
def stub_scorer(monkeypatch):
    monkeypatch.setattr(episode, "score_attempts", engine_fakes.stub_scores)


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory, base_model):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(episode, "score_attempts", engine_fakes.stub_scores)
        mp.setattr(member_module, "GRACE_S", 0)
        tmp_path = tmp_path_factory.mktemp("whole")
        writes = []
        real_mine = Member.mine
        mp.setattr(Member, "mine", lambda self: writes.append(self.id) or real_mine(self))
        run = engine_fakes.advance(engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS), base_model,
                                   ["a", "b"])
        return engine_fakes.outcome(run.dir), run.stand_in.calls, writes.count("a")


def _records(gz: bytes) -> list:
    import gzip

    return [json.loads(line) for line in gzip.decompress(gz).decode().splitlines()]


def test_a_run_leaves_what_its_config_says(uninterrupted):
    out, calls, _ = uninterrupted
    assert calls == 2 * 7 * TURNS  # each member: probes at steps 0, 2 and 4, and four steps, turn by turn
    for m in ("a", "b"):  # the same three problems a step, each member's own episodes of them
        state = out[m]["state"]
        assert state["status"] == "done" and state["step"] == 4 and state["failure"] is None
        assert [p["step"] for p in state["probes"]] == [0, 2, 4]
        assert [h["step"] for h in out[m]["history"]] == [0, 1, 2, 3] and all(
            h["problems"] == 3 for h in out[m]["history"])
        # without a warmup every update is at the member's own rate
        assert [h["lr"] for h in out[m]["history"]] == [{"a": 1e-3, "b": 5e-4}[m]] * 4
        # three problems, two episodes of each, the given program and two turns
        assert len(_records(out[m]["files"]["episodes/step_000003.jsonl.gz"])) == 3 * 2 * (1 + TURNS)
        # one resumable checkpoint, the last; adapters kept where training.keep says, in bf16
        assert sorted(f for f in out[m]["files"] if f.startswith(("checkpoints/", "adapters/"))) == [
            *(f"adapters/step_00000{s}/{f}" for s in (2, 4) for f in ("adapter_config.json",
                                                                    "adapter_model.safetensors")),
            "checkpoints/step_000004/adapter_config.json", "checkpoints/step_000004/adapter_model.safetensors",
            "checkpoints/step_000004/optimizer.pt"]
        assert set(state["checkpoint"]) == {"adapter_sha256", "optimizer_sha256"}
    assert set(out["a"]["state"]["probes"][0]["score_by_role"]) == {"training", "selection"}


def test_kept_adapters_are_bf16_and_serve_as_the_checkpoint_does(tmp_path, base_model):
    run = engine_fakes.advance(engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS[:1], steps=2), base_model, ["a"])
    d = run.dir / "members" / "a"
    kept, exact = load_file(d / "adapters/step_000002/adapter_model.safetensors"), load_file(
        d / "checkpoints/step_000002/adapter_model.safetensors")
    assert {t.dtype for t in kept.values()} == {torch.bfloat16} and {t.dtype for t in exact.values()} == {torch.float32}
    assert all(torch.equal(kept[k], exact[k].to(torch.bfloat16)) for k in exact)  # what the server makes of either


def test_a_member_killed_at_any_generation_resumes_to_the_same_end(uninterrupted, tmp_path, base_model):
    for fail_at in range(1, 7 * TURNS + 1):
        run_dir = engine_fakes.stub_run_dir(tmp_path / str(fail_at), "r", MEMBERS)
        with pytest.raises(RuntimeError, match="killed"):
            engine_fakes.advance(run_dir, base_model, ["a"], fail_at)
        engine_fakes.advance(run_dir, base_model, ["a"])
        assert engine_fakes.outcome(run_dir) == {"a": uninterrupted[0]["a"]}, f"killed at generation {fail_at}"


def test_a_member_killed_before_any_write_resumes_to_the_same_end(uninterrupted, tmp_path, base_model, monkeypatch):
    real_mine = Member.mine
    for kill_at in range(1, uninterrupted[2] + 1):
        run_dir = engine_fakes.stub_run_dir(tmp_path / str(kill_at), "r", MEMBERS)
        checks = []

        def mine(self):
            checks.append(1)
            if len(checks) == kill_at:
                raise Killed
            real_mine(self)
        monkeypatch.setattr(Member, "mine", mine)
        with pytest.raises(Killed):
            engine_fakes.advance(run_dir, base_model, ["a"])
        monkeypatch.setattr(Member, "mine", real_mine)
        engine_fakes.advance(run_dir, base_model, ["a"])
        assert engine_fakes.outcome(run_dir) == {"a": uninterrupted[0]["a"]}, f"killed before write {kill_at}"


@pytest.mark.parametrize("where", ["checkpoint", "record"])
def test_a_member_killed_in_the_middle_of_a_write_resumes_to_the_same_end(uninterrupted, tmp_path, base_model,
                                                                          monkeypatch, where):
    """A checkpoint with its adapter written and its optimizer state not, or a record written and not renamed: what
    is left is discarded."""
    target = (member_module.torch, "save") if where == "checkpoint" else (records.os, "replace")
    real, calls = getattr(*target), []

    def dies(*args, **kw):
        calls.append(1)
        if len(calls) == 3:
            raise Killed
        return real(*args, **kw)
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS)
    monkeypatch.setattr(*target, dies)
    with pytest.raises(Killed):
        engine_fakes.advance(run_dir, base_model, ["a"])
    monkeypatch.setattr(*target, real)
    assert any(p.name.startswith(".") for p in (run_dir / "members" / "a").rglob("*"))  # half-written
    engine_fakes.advance(run_dir, base_model, ["a"])
    assert engine_fakes.outcome(run_dir) == {"a": uninterrupted[0]["a"]}
    assert not any(p.name.startswith(".") for p in (run_dir / "members" / "a").rglob("*"))


def test_of_two_processes_on_one_member_exactly_one_goes_on(uninterrupted, tmp_path, base_model, monkeypatch):
    """A second process takes the member while the first generates a step: the first stops at its next write,
    writing nothing more, and the second, after its grace period, resumes from the last commit to the same end."""
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS)
    first = engine_fakes.advance(run_dir, base_model, [])
    second = engine_fakes.advance(run_dir, base_model, [])
    held = Member(first, "a")
    held.take()
    held.restore()
    newcomer, generate = Member(second, "a"), first.stand_in.generate

    def taken_meanwhile(requests):
        if first.stand_in.calls == 2 * TURNS:  # the first process plays step 1, its step 0 committed
            newcomer.take()
        return generate(requests)
    first.stand_in.generate = taken_meanwhile
    with pytest.raises(SystemExit, match="a was taken by another process") as stopped, engine_fakes.phases(first):
        worker.advance(first, held, {})
    assert stopped.value.code not in (None, 0)  # an error: the member is neither done nor ended
    assert read_json(run_dir / "members" / "a" / "state.json")["step"] == 1  # nothing written after the takeover
    monkeypatch.setattr(member_module, "GRACE_S", 0.2)
    newcomer.restore()
    assert time.monotonic() - newcomer.taken >= 0.2  # it waited for the first process's last write
    with engine_fakes.phases(second):
        worker.advance(second, newcomer, {})
    assert engine_fakes.outcome(run_dir) == {"a": uninterrupted[0]["a"]}


@pytest.fixture
def halfway(tmp_path, base_model):
    """Member a of a four-step run, stopped by a kill after committing step 2."""
    run_dir = engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS)
    with pytest.raises(RuntimeError, match="killed"):
        engine_fakes.advance(run_dir, base_model, ["a"], fail_at=3 * TURNS + 1)  # the probe at 2
    d = run_dir / "members" / "a"
    assert read_json(d / "state.json")["step"] == 2

    def restore():  # and load the weights, as a trainer phase does
        run = engine_fakes.advance(run_dir, base_model, [])
        m = Member(run, "a")
        m.take()
        m.restore()
        run.policy = make_policy(base_model)
        m.load_weights()
        return m
    return d, restore


def test_a_state_or_checkpoint_other_than_the_committed_one_is_refused(halfway):
    d, restore = halfway
    state, ckpt = (d / "state.json").read_text(), d / "checkpoints" / "step_000002"
    files = {p: p.read_bytes() for p in ckpt.iterdir()}

    def refused(match):
        with pytest.raises(SystemExit, match=match):
            restore()
        (d / "state.json").write_text(state)
        for p, data in files.items():
            p.write_bytes(data)

    weights = ckpt / "adapter_model.safetensors"
    weights.write_bytes(files[weights][:-1] + bytes([files[weights][-1] ^ 1]))  # one bit
    refused("is not the checkpoint state.json commits")
    (ckpt / "optimizer.pt").unlink()
    refused("is not the checkpoint state.json commits")
    (d / "state.json").write_text(state[:-5])
    refused("unreadable")
    write_json(d / "state.json", {**json.loads(state), "seed": 99})
    refused("started with seed 99")
    course = json.loads(state)["course"]
    write_json(d / "state.json", {**json.loads(state), "course": {**course, "training": {**course["training"],
                                                                                         "lr": 1.0}}})
    refused("started on the course")
    history = (d / "history.jsonl").read_text()
    (d / "history.jsonl").write_text(history.splitlines(keepends=True)[0])
    refused("step 2 is committed, but the history holds the steps \\[0\\]")
    (d / "history.jsonl").write_text(history)
    m = restore()  # the committed step, as it was
    assert m.state.step == 2 and m.weights.optimizer is not None


def test_a_checkpoint_that_cannot_be_written_leaves_nothing_and_stops_the_member(halfway, monkeypatch):
    d, restore = halfway
    m = restore()

    def full(*args, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(member_module.torch, "save", full)
    with pytest.raises(SystemExit, match="writing .*step_000003 failed .*No space left on device.* nothing of it is "
                                         "left, and the member stops at step 2"):
        m.save(m.checkpoint_dir(3), exact=True)
    assert sorted(p.name for p in (d / "checkpoints").iterdir()) == ["step_000002"]


def test_adapter_files_roundtrip(tmp_path, base_model):
    policy = make_policy(base_model)
    w = policy.new_member(seed=3, b_std=0.1)
    policy.save_adapter(w, tmp_path / "a")
    loaded = policy.load_adapter(tmp_path / "a")
    assert all(torch.equal(loaded[k], w.lora[k]) for k in w.lora)
    assert (tmp_path / "a" / "adapter_config.json").exists()
    seqs = [Sequence([1, 2, 3], [4, 5], 1.0)]
    assert torch.equal(policy.logprobs(w, seqs)[0], policy.logprobs(type(w)(loaded), seqs)[0])


def test_revision_keeps_the_diff_of_uncommitted_code_and_a_deployed_tree_names_its_own(tmp_path, monkeypatch,
                                                                                       caplog):
    import subprocess

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="neither a git checkout nor a tree with a REVISION file"):
        cli.revision("r")
    (tmp_path / "REVISION").write_text("abc123\n")  # what the deploy writes into a tree without .git
    assert cli.revision("r") == "abc123"
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / "a.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "a.py"], check=True)
    subprocess.run(["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "a"], check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert cli.revision("r") == head and not (tmp_path / "logs").exists()  # a checkout: git, not the file
    (tmp_path / "a.py").write_text("x = 2\n")
    with caplog.at_level("INFO"):
        assert cli.revision("r") == head + "-dirty"
    assert "working tree dirty" in caplog.text and "a.py" in caplog.text
    patch = next((tmp_path / "logs" / "r").glob("uncommitted-*.patch"))
    assert b"+x = 2" in patch.read_bytes() and patch.name[12:24] in caplog.text


def test_an_appended_history_line_is_flushed_to_disk_before_the_append_returns(tmp_path, monkeypatch):
    """Commit appends the history line, then writes the state that names its step: a machine that goes down between
    the two must not leave a state whose history line never reached the disk."""
    synced, real = [], os.fsync

    def fsync(fd):
        synced.append(Path(os.readlink(f"/proc/self/fd/{fd}")).name)
        real(fd)
    monkeypatch.setattr(records.os, "fsync", fsync)
    records.append_jsonl(tmp_path / "history.jsonl", {"step": 0})
    assert synced == ["history.jsonl"] and records.read_jsonl(tmp_path / "history.jsonl") == [{"step": 0}]
