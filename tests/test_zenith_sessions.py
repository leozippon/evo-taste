"""The session scripts of the Compute side (scripts/zenith/fetch_members.sh, fetch_evaluation.sh): without the machine
named in ZGCA_INSTANCE, or with wrong arguments, they stop before any platform call. `compute` is stood in for by a
script on PATH that records its calls."""

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]


@pytest.mark.parametrize("script, args", (("fetch_members.sh", ["r", "m00"]), ("fetch_evaluation.sh", ["r", "x8"])))
def test_a_session_needs_its_machine_and_its_arguments_before_any_platform_call(tmp_path, script, args):
    (tmp_path / "compute").write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/calls\n')
    (tmp_path / "compute").chmod(0o755)

    def session(argv, **env):
        return subprocess.run(["bash", f"scripts/zenith/{script}", *argv], cwd=REPO, capture_output=True, text=True,
                              env={"PATH": f"{tmp_path}:/usr/bin:/bin", **env})
    r = session(args)
    assert r.returncode != 0 and "ZGCA_INSTANCE" in r.stderr
    r = session(args[:1], ZGCA_INSTANCE="machine")
    assert r.returncode == 2 and "usage" in r.stderr
    assert not (tmp_path / "calls").exists()
