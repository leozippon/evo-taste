"""The session scripts of the Compute side (scripts/zenith/fetch_members.sh, fetch_evaluation.sh, session.sh): without
the machine named in ZGCA_INSTANCE, or with wrong arguments, they stop before any platform call, and a session's stop
timer stops its machine unless the session saw it stopped. `compute` is stood in for by a script on PATH that records
its calls."""

import subprocess
import time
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


@pytest.mark.parametrize("seen, stops", (("STOPPED", 1), ("RUNNING", 2)))
def test_the_stop_timer_is_cancelled_only_once_the_machine_is_seen_stopped(tmp_path, seen, stops):
    """A session arms a timer that stops its machine whatever happens to the session, and cancels it only when the
    machine is seen stopped; a machine not seen stopped is stopped again by the timer."""
    (tmp_path / "compute").write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/calls\n[ "$3" = state ] && echo {seen}\n'
                                      'exit 0\n')
    (tmp_path / "compute").chmod(0o755)
    r = subprocess.run(["bash", "-c", "source scripts/zenith/session.sh && STOP_AFTER_S=1 && work() { :; } && "
                        "session work"], cwd=REPO, capture_output=True, text=True, timeout=60,
                       env={"PATH": f"{tmp_path}:/usr/bin:/bin", "ZGCA_INSTANCE": "machine"})
    time.sleep(1.5)  # past the timer's time: a cancelled timer has stopped nothing
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls.count("zenith instance stop machine") == stops
    assert r.returncode == (0 if seen == "STOPPED" else 1)
    assert ("stop timer cancelled" in r.stdout) == (seen == "STOPPED")
