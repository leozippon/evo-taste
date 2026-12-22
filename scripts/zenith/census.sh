#!/usr/bin/env bash
# The first job of a census run on Zenith, through engine.sh, which puts the run's weights in place first (the run's
# tokenizer is read even though no server starts):
#   bash scripts/zenith/engine.sh RUN bash scripts/zenith/census.sh RUN
# Builds RUN's problems (`worker prepare`, 32 processes, no GPU) and runs the self-test's reference programs on exactly
# those problems, of every family they hold, so that no episode is played on a problem that fails it.
set -uo pipefail
run="$1"
python -m evotaste.worker prepare "$run" --builders 32 || exit 1
python -m evotaste.open_tasks.selftest --run "$run" || exit 1
echo "summary: census $run prepared, self-test passed on every problem"
