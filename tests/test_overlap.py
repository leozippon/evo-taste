"""Overlapped steps of a two-card worker (`worker.step_overlapped`): every member ends with exactly the records,
probes and adapters of the sequential worker, whatever the order in which members take their turns and however long
each one's generation takes, and a worker killed in the middle of the pipeline resumes to the same end."""

import pytest

from evotaste import member as member_module
from tests import engine_fakes
from tests.conftest import TINY_PROFILE

# different courses: another learning rate, more attempts per problem
MEMBERS = [{"id": "a", "seed": 1}, {"id": "b", "seed": 2, "overrides": {"lr": 5e-4}},
           {"id": "c", "seed": 3, "role": "baseline", "overrides": {"rollouts": 6}}]
IDS = ["a", "b", "c"]


def run_dir(tmp_path):
    return engine_fakes.stub_run_dir(tmp_path, "r", MEMBERS, steps=5, profile={**TINY_PROFILE, "cards": 2})


@pytest.fixture(scope="module")
def sequential(tmp_path_factory, base_model):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(member_module, "score_attempts", engine_fakes.stub_scores)
        tmp_path = tmp_path_factory.mktemp("seq")
        return engine_fakes.outcome(engine_fakes.advance(run_dir(tmp_path), base_model, tmp_path / "shm", IDS).dir)


@pytest.mark.parametrize("ids, slow", [(["a", "b", "c"], ()), (["c", "b", "a"], ("a",)), (["b", "a", "c"], ("b",))])
def test_overlapped_steps_leave_every_member_the_sequential_records(sequential, tmp_path, base_model, monkeypatch,
                                                                    ids, slow):
    monkeypatch.setattr(member_module, "score_attempts", engine_fakes.stub_scores)
    run = engine_fakes.advance(run_dir(tmp_path), base_model, tmp_path / "shm", ids, slow=slow, overlap=True)
    got = engine_fakes.outcome(run.dir)
    assert got.keys() == sequential.keys() == set(IDS)
    for member in got:
        assert got[member] == sequential[member], member
    assert [h["step"] for h in got["c"]["history"]] == [0, 1, 2, 3, 4] and got["c"]["state"]["status"] == "done"
    assert len(run.sampler.threads) == 1  # one sampler thread for the worker's life, through every probe


@pytest.mark.parametrize("fail_at", [3, 6, 9])  # in the first steps, while a member is updated, around a probe
def test_a_worker_killed_in_the_pipeline_resumes_to_the_same_end(sequential, tmp_path, base_model, monkeypatch,
                                                                 fail_at):
    monkeypatch.setattr(member_module, "score_attempts", engine_fakes.stub_scores)
    d = run_dir(tmp_path)
    with pytest.raises(RuntimeError, match="killed"):  # checkpoints at probes only: the restart makes steps again
        engine_fakes.advance(d, base_model, tmp_path / "shm1", IDS, fail_at, overlap=True, checkpoint_every=2)
    engine_fakes.advance(d, base_model, tmp_path / "shm2", IDS, overlap=True, checkpoint_every=2)
    assert engine_fakes.outcome(d) == sequential
