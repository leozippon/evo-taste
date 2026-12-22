"""The Zenith tool's command line: what belongs to the tool and what to the job is decided by the first `--` alone.
A job once failed because an option of the tool was passed into its command."""

import importlib.util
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


@pytest.mark.parametrize("argv", (["submit", "smoke", "--revision", "r", "--max-jobs", "1", "--gpus", "2"],
                                  ["submit", "smoke", "--revision", "r", "--max-jobs", "1", "--"],
                                  ["submit", "smoke", "--max-jobs", "1", "--", "true"],
                                  ["show", "some-id", "--", "bash"]))
def test_a_submission_without_a_command_and_a_command_where_none_belongs_are_refused(argv):
    with pytest.raises(SystemExit):
        zenith.arguments(argv)
