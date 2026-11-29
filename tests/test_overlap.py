"""Overlapped steps of a two-card worker (`worker.step_overlapped`): every member ends with exactly the records,
probes and adapters of the sequential worker, whatever the order in which members take their turns and however long
each one's generation takes, and a worker killed in the middle of the pipeline resumes to the same end."""

import json
import threading
import time

import pytest

from evotaste import worker
from evotaste import member as member_module
from evotaste.records import read_jsonl, read_jsonl_gz
from tests import engine_fakes
from tests.conftest import TINY_PROFILE, make_policy

MEMBERS = [
    {"id": "a", "seed": 1},
    {"id": "b", "seed": 2, "overrides": {"amplification": {"self_imitation": 0.5}}},
    {"id": "a1", "seed": 11, "parent": {"member": "a", "step": 1}},  # starts when a has passed its clone point
]
CONFIG = {"profile": {**TINY_PROFILE, "cards": 2}, "strata": {"path": "strata.tsv", "sha256": "0" * 64},
          "seeding": {"method": "none"},
          "amplification": {"steps": 5, "prompts": 3, "rollouts": 3, "max_tokens": 12, "lr": 1e-3,
                            "length": {"free": 6, "slope": 0.25}},
          "probes": {"every": 2, "max_tokens": 12}, "culling": {"enabled": False},
          "trainer": {"check_tokens": 20, "check_rollouts": 4}}


class StubSampler(engine_fakes.FakeSampler):
    """The stand-in sampler with its own copy of the model, which it scores with in the sampler thread while the
    trainer's copy updates another member; a generation for a member in `slow` takes longer, and the `fail_at`-th
    generation raises, as when the worker is killed. `threads` are the threads that generated besides the main one."""

    def __init__(self, policy, root, slow=()):
        super().__init__(policy, root)
        self.slow, self.fail_at, self.calls, self.threads = set(slow), None, 0, set()

    def generate(self, requests):
        self.calls += 1
        if threading.current_thread() is not threading.main_thread():
            self.threads.add(threading.current_thread())
        if self.calls == self.fail_at:
            raise RuntimeError("killed")
        if any(r.model.split("@")[0] in self.slow for r in requests):
            time.sleep(0.3)
        return super().generate(requests)


def make_run(tmp_path, base_model, name, slow=()):
    run = engine_fakes.FakeRun(engine_fakes.write_run(tmp_path, {**CONFIG, "name": name, "members": MEMBERS}))
    run.policy = make_policy(base_model)
    run.sampler = StubSampler(make_policy(base_model), tmp_path / f"shm-{name}", slow)
    for context in [None, *run.contexts]:  # what prepare generates
        worker.base_probe(run, run.sampler, context)
    return run


def outcome(run) -> dict:
    """Everything a member's run leaves on disk, without times, adapter-version names and durations."""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if k not in ("time", "timing", "version", "update_s")}
        return [clean(v) for v in x] if isinstance(x, list) else x
    out = {}
    for d in sorted((run.dir / "members").iterdir()):
        files = {"state": json.loads((d / "state.json").read_text()), "history": read_jsonl(d / "history.jsonl"),
                 "probes": read_jsonl(d / "probes.jsonl")}
        for sub in ("rollouts", "probe_responses"):
            files.update({f"{sub}/{p.name}": read_jsonl_gz(p) for p in sorted((d / sub).glob("*.jsonl.gz"))})
        files.update({f"checkpoints/{p.parent.name}": p.read_bytes()
                      for p in sorted((d / "checkpoints").glob("*/adapter_model.safetensors"))})
        out[d.name] = clean(files)
    return out


@pytest.fixture(scope="module")
def sequential(tmp_path_factory, base_model):
    mp = pytest.MonkeyPatch()
    mp.setattr(member_module, "score_many", engine_fakes.score_many)
    run = make_run(tmp_path_factory.mktemp("seq"), base_model, "seq")
    worker.advance(run, [m["id"] for m in MEMBERS])
    yield outcome(run)
    mp.undo()


@pytest.mark.parametrize("slots, slow", [(["a", "b", "a1"], ()), (["a1", "b", "a"], ("a",)), (["b", "a", "a1"], ("b",))])
def test_overlapped_steps_leave_every_member_the_sequential_records(sequential, tmp_path, base_model, monkeypatch,
                                                                    slots, slow):
    monkeypatch.setattr(member_module, "score_many", engine_fakes.score_many)
    run = make_run(tmp_path, base_model, "ov", slow)
    worker.advance(run, slots, overlap=True)
    got = outcome(run)
    assert got.keys() == sequential.keys() == {"a", "b", "a1"}
    for lineage in got:
        assert got[lineage] == sequential[lineage], lineage
    steps = [r["step"] for r in read_jsonl(run.dir / "members" / "a1" / "history.jsonl")]
    assert steps == [1, 2, 3, 4] and got["a1"]["state"]["status"] == "done"
    # one sampler thread for the worker's life, through every probe and clone-point drain: processes the verifiers
    # start from it (on its first scoring) die with the thread that started them
    assert len(run.sampler.threads) == 1


def test_a_worker_killed_in_the_pipeline_resumes_to_the_same_end(sequential, tmp_path, base_model, monkeypatch):
    monkeypatch.setattr(member_module, "score_many", engine_fakes.score_many)
    run = make_run(tmp_path, base_model, "kill")
    run.sampler.fail_at = run.sampler.calls + 6  # in the middle of the steps, while a member is being updated
    with pytest.raises(RuntimeError, match="killed"):
        worker.advance(run, ["a", "b", "a1"], overlap=True)
    resumed = engine_fakes.FakeRun(run.dir)  # a new process: state from disk, no adapter served yet
    resumed.policy = make_policy(base_model)
    resumed.sampler = StubSampler(make_policy(base_model), tmp_path / "shm-resumed")
    worker.advance(resumed, ["a", "b", "a1"], overlap=True)
    got = outcome(resumed)
    for lineage in sequential:
        assert got[lineage] == sequential[lineage], lineage
