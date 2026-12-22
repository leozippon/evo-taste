#!/usr/bin/env bash
# The first job of a run on Zenith, through engine.sh, which puts the run's weights in place first:
#   bash scripts/zenith/engine.sh RUN bash scripts/zenith/prepare.sh RUN MEMBER
# Prepares RUN (`worker prepare`, its problems built on 32 processes) and measures the consistency check on MEMBER's
# untrained first step (`worker check`, which writes nothing of the member). The check's JSON is kept in
# $JOB_OUTPUT/check.json and its measures without the rows go to the platform's log as a summary line.
set -uo pipefail
run="$1"
member="$2"
python -m evotaste.worker prepare "$run" --builders 32 || exit 1
python -m evotaste.worker check "$run" --member "$member" > "$JOB_OUTPUT/check.json" || exit 1
python -c 'import json, sys; c = json.load(sys.stdin); c.pop("rows"); print("summary: check", json.dumps(c))' \
    < "$JOB_OUTPUT/check.json"
