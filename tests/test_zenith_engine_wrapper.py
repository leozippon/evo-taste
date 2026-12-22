"""The job wrapper of engine commands (scripts/zenith/engine.sh): no work without verified weights, and only the
worker's step commits and the exit status in the platform's log. `python` is stood in for by a script on PATH that
answers the engine's describe and the weights check."""

import subprocess
import time
from pathlib import Path

REPO = Path(__file__).parents[1]
STUB = """#!/bin/sh
case "$1 $2 $3" in
  "-m evotaste.worker describe") echo '{"model": "m", "members": {}}' ;;
  "scripts/zenith/weights.py ensure m") echo "weights m: checked"; exit "$WEIGHTS_STATUS" ;;
  "scripts/zenith/weights.py top-up m") echo "topped up with $ZENITH_MODEL_CACHE_GIB GiB" ;;
  *) exec python3 "$@" ;;
esac
"""
WORK = ("echo noise; echo 'member m00 committed step 1 of 2'; echo 'member m00 committed step 2 of 2 late'; "
        "echo 'summary: check {}'; exit 3")


def wrap(tmp_path: Path, weights_status: int, **request: str) -> subprocess.CompletedProcess:
    (tmp_path / "bin").mkdir(exist_ok=True)
    (tmp_path / "bin" / "python").write_text(STUB)
    (tmp_path / "bin" / "python").chmod(0o755)
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "JOB_OUTPUT": str(tmp_path),
           "WEIGHTS_STATUS": str(weights_status), **request}
    return subprocess.run(["bash", "scripts/zenith/engine.sh", "r", "bash", "-c", WORK], cwd=REPO, env=env,
                          capture_output=True, text=True)


def test_work_starts_only_on_verified_weights_and_the_log_shows_only_step_commits(tmp_path):
    r = wrap(tmp_path, 1)
    assert r.returncode == 1 and "noise" not in r.stdout and not (tmp_path / "engine.log").exists()
    r = wrap(tmp_path, 0)
    assert r.returncode == 3
    assert r.stdout.splitlines() == ["weights m: checked", "engine: bash -c " + WORK,
                                     "member m00 committed step 1 of 2", "summary: check {}", "engine: exit 3"]
    assert "noise" in (tmp_path / "engine.log").read_text()
    assert not (tmp_path / "cache.log").exists()  # no cache budget in the request: no cache


def test_a_cache_budget_tops_the_cache_up_beside_the_work_and_only_after_verified_weights(tmp_path):
    r = wrap(tmp_path, 1, ZENITH_MODEL_CACHE_GIB="12")
    assert r.returncode == 1 and not (tmp_path / "cache.log").exists()
    r = wrap(tmp_path, 0, ZENITH_MODEL_CACHE_GIB="12")
    assert r.returncode == 3 and "topped up" not in r.stdout
    log, deadline = tmp_path / "cache.log", time.monotonic() + 10
    while not (log.exists() and log.read_text()) and time.monotonic() < deadline:  # it may outlive the work
        time.sleep(0.05)
    assert log.read_text() == "topped up with 12 GiB\n"
