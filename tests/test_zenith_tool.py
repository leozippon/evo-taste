"""The Zenith tool's command line and a job's entrypoint: what belongs to the tool and what to the job is decided by the
first `--` alone (a job once failed because an option of the tool was passed into its command), and a request's
settings reach the job's command."""

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("zenith", Path(__file__).parents[1] / "scripts/zenith/zenith.py")
zenith = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zenith)


@pytest.mark.parametrize("argv", (["submit", "smoke", "--revision", "r", "--max-jobs", "1", "--gpus", "2", "--",
                                   "bash", "check.sh", "--gpus", "x"],
                                  ["submit", "--gpus", "2", "smoke", "--max-jobs", "1", "--revision", "r", "--",
                                   "bash", "check.sh", "--gpus", "x"]))
def test_the_job_gets_exactly_what_follows_the_separator(argv):
    args, command = zenith.arguments(argv)
    assert (args.name, args.gpus, args.revision, command) == ("smoke", 2, "r", ["bash", "check.sh", "--gpus", "x"])
    assert zenith.body(args.name, "r", command)["entrypoint"] == \
        f"bash {zenith.HOME}/code/r/scripts/zenith/job.sh bash check.sh --gpus x"


def test_the_settings_of_a_request_reach_the_command_of_its_job(monkeypatch, tmp_path):
    """A setting in the request's `envs` field did not reach a job's command, so they travel on the entrypoint."""
    monkeypatch.setattr(zenith, "HOME", str(tmp_path))
    job = tmp_path / "code/r/scripts/zenith/job.sh"
    job.parent.mkdir(parents=True)
    job.write_text('printf "%s\\n" "$ZENITH_MODEL_CACHE_GIB" "$EVOTASTE_MODELS" "$@"\n')
    request = zenith.body("evotaste-x", "r", ["python", "-c", "print('a b')"],
                          {"ZENITH_MODEL_CACHE_GIB": "10", "EVOTASTE_MODELS": "/a dir"})
    assert "envs" not in request
    out = subprocess.run(["bash", "-c", request["entrypoint"]], capture_output=True, text=True, check=True,
                         env={"PATH": os.environ["PATH"]}).stdout
    assert out.splitlines() == ["10", "/a dir", "python", "-c", "print('a b')"]


@pytest.mark.parametrize("argv", (["submit", "smoke", "--revision", "r", "--max-jobs", "1", "--gpus", "2"],
                                  ["submit", "smoke", "--revision", "r", "--max-jobs", "1", "--"],
                                  ["submit", "smoke", "--max-jobs", "1", "--", "true"],
                                  ["show", "some-id", "--", "bash"]))
def test_a_submission_without_a_command_and_a_command_where_none_belongs_are_refused(argv):
    with pytest.raises(SystemExit):
        zenith.arguments(argv)


def test_a_machine_is_created_once_on_its_first_admission_and_its_name_never_again(monkeypatch, tmp_path):
    """Failed and refused admission checks are made again; the creation is recorded before it is sent, and the ID
    comes from the operation's instance record (the machine list lagged behind a creation)."""
    monkeypatch.setattr(zenith, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(zenith.time, "sleep", lambda s: None)
    answers = iter([{"status": "blocked", "reason_code": "insufficient_cpu_capacity"}, zenith.PlatformError("503"),
                    {"status": "allowed", "reason_code": "allowed"}])
    states = iter(["CLAIMED", "RUNNING", "SUCCEEDED"])
    calls = []

    def api(method, path, body=None, key=None):
        calls.append(path)
        if path.endswith("/admission"):
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer
        if path.endswith("/instances"):
            assert [(e["event"], e["key"]) for e in zenith.events()] == [("machine", key)]
            assert body["execution_class"] == "standard" and body["resource_zone"] == zenith.ZONE
            return {"operation_id": "op"}
        if path == "/pt/api/operations/op":
            return {"operation": {"state": next(states), "instance_url": "/pt/api2/ai/instances/v/i"}}
        assert path == "/pt/api2/ai/instances/v/i"
        return {"instance": {"id": "machine-id"}}

    monkeypatch.setattr(zenith, "api", api)
    assert zenith.machine("evotaste-sync", "offering", 1) == "machine-id"
    assert sum(p.endswith("/instances") for p in calls) == 1
    calls.clear()
    with pytest.raises(SystemExit, match="already records"):
        zenith.machine("evotaste-sync", "offering", 1)
    assert calls == []


def test_a_machine_without_admission_in_time_is_not_created(monkeypatch, tmp_path):
    monkeypatch.setattr(zenith, "LEDGER", tmp_path / "ledger.jsonl")
    calls = []
    monkeypatch.setattr(zenith, "api", lambda method, path, body=None, key=None: calls.append(path) or
                        {"status": "blocked", "reason_code": "insufficient_cpu_capacity"})
    with pytest.raises(SystemExit, match="no admission"):
        zenith.machine("evotaste-sync", "offering", 0)
    assert len(calls) == 1 and calls[0].endswith("/admission") and zenith.events() == []
