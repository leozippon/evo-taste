#!/usr/bin/env bash
# The entrypoint of every EvoTaste job on Zenith:  bash <home>/code/<revision>/scripts/zenith/job.sh COMMAND [ARG...]
# Runs COMMAND from this revision's tree in the platform environment and keeps its output under <home>/jobs/, since
# the platform's log keeps at most 1000 lines.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" || exit 1
out="$ZENITH_HOME/jobs/$(date -u +%Y%m%dT%H%M%SZ)-$(hostname)"
mkdir -p "$out" && cd "$ZENITH_CODE" || exit 1
echo "output in $out, revision $(cat REVISION)"
export JOB_OUTPUT="$out"
"$@" > >(tee "$out/stdout.log") 2> >(tee "$out/stderr.log" >&2)
status=$?
echo "$status" > "$out/exit-status"
exit "$status"
