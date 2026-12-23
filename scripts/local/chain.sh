#!/usr/bin/env bash
# chain.sh RUN CARD MEMBER...: on one card of this machine, prepare RUN if it is not prepared yet, then run the members
# one after another, each to its end. Exit codes go to logs/RUN/prepare.exit and logs/RUN/<member>.exit, output to the
# logs beside them. Start it detached (setsid nohup). One chain per run prepares it; give a second chain of the same
# run AFTER=logs/RUN/prepare.exit.
#   AFTER=<file>        wait for that file before anything else
#   PAUSE="HHMM HHMM"   the card is someone else's between these times of day: a member still running at the first is
#                       stopped and started again at the second, and resumes where it stopped
set -u
run=$1; card=$2; shift 2
cd "$(dirname "$0")/../.." && source scripts/env.sh >/dev/null 2>&1 || exit 1
logs=logs/$run; mkdir -p "$logs"

paused() {  # inside the PAUSE window now
    [ -n "${PAUSE:-}" ] || return 1
    set -- $PAUSE
    local now; now=$(date +%H%M)
    [ "$now" -ge "$1" ] && [ "$now" -lt "$2" ]
}

[ -z "${AFTER:-}" ] || until [ -e "$AFTER" ]; do sleep 60; done
if [ ! -e "runs/$run/prepared.json" ]; then
    CUDA_VISIBLE_DEVICES=$card python -m evotaste.worker prepare "$run" >> "$logs/prepare.log" 2>&1
    code=$?; echo $code > "$logs/prepare.exit"; [ $code -eq 0 ] || exit 1
fi
for m in "$@"; do
    while :; do
        while paused; do sleep 60; done
        CUDA_VISIBLE_DEVICES=$card python -m evotaste.worker run "$run" --member "$m" >> "$logs/$m.log" 2>&1 &
        pid=$!
        ( until paused; do sleep 60; done; kill $pid ) &  # the worker's server ends with it
        guard=$!
        wait $pid; code=$?
        kill $guard 2>/dev/null; wait $guard 2>/dev/null
        paused && [ $code -ne 0 ] || break
    done
    echo $code > "$logs/$m.exit"
done
