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
