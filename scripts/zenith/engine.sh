#!/usr/bin/env bash
# An engine command in a Zenith job, run through job.sh from the code directory:
#   bash scripts/zenith/engine.sh RUN COMMAND [ARG...]
# Puts the weights of RUN's model in place and verifies them (scripts/zenith/weights.py), and only then runs COMMAND.
# Its whole output goes to $JOB_OUTPUT/engine.log on personal storage; standard output, which is all the platform's
# job log shows (at most 1,000 lines), gets only the worker's step commits, lines the command marks `summary: `, and
# the exit status.
set -uo pipefail
run="$1"
shift
# The run's model, as the engine describes the run.
pick='import json, sys; print(json.load(sys.stdin)["model"])'
model="$(python -m evotaste.worker describe "$run" | python -c "$pick")" \
    || { echo "engine: cannot describe $run"; exit 1; }
python scripts/zenith/weights.py ensure "$model" || exit 1
# With a cache budget in the request, the verified copy tops up the model cache beside the work; a job that ends or
# is stopped first leaves the cache as it was before the file being copied.
if [ -n "${ZENITH_MODEL_CACHE_GIB+set}" ]; then
    python scripts/zenith/weights.py top-up "$model" >> "$JOB_OUTPUT/cache.log" 2>&1 < /dev/null &
fi
echo "engine: $*"
shown='^(member [^ ]+ committed step [0-9]+ of [0-9]+|summary: .*)$'
"$@" 2>&1 | tee -a "$JOB_OUTPUT/engine.log" | grep --line-buffered -E "$shown"
status="${PIPESTATUS[0]}"
echo "engine: exit $status"
exit "$status"
