#!/usr/bin/env bash
# One session on our setup machine: copy a training run's records here for its report, move the last checkpoint of
# each finished member here, and measure personal storage; the machine is always stopped.
#   ZGCA_INSTANCE=<machine> bash scripts/zenith/fetch_members.sh RUN MEMBERS [FINISHED]
# MEMBERS and FINISHED are comma-separated member ids. Into runs/RUN/ it copies config.yaml, prepared.json, problems/,
# base/ and per member state.json (first), history.jsonl, probes/ and episodes/, never adapters, and the run's engine
# logs into logs/zenith/RUN-logs/, then compares SHA-256 lists of the copied run files on both sides. A FINISHED
# member whose copied state.json says done has its last checkpoint copied here and compared by SHA-256, and only then
# is that checkpoint removed on the platform.
set -u
[ $# -ge 2 ] && [ $# -le 3 ] || { echo "usage: ZGCA_INSTANCE=<machine> $0 RUN MEMBERS [FINISHED]" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/session.sh" || exit 1
run=$1 members=${2//,/ } finished=${3:-}
finished=${finished//,/ }
there=$ZHOME/runs/$run here=runs/$run logs=logs/zenith/$run-logs sums=logs/zenith/ops/$run-sums

fetch() {
    local paths="config.yaml prepared.json problems base" m d c step
    mkdir -p "$here/problems" "$here/base" "$logs" "$sums"
    dev copy -rlpt "dev:$there/config.yaml" "$here/"
    dev copy -rlpt "dev:$there/prepared.json" "$here/"
    dev copy -rlpt "dev:$there/problems/" "$here/problems/"
    dev copy -rlpt "dev:$there/base/" "$here/base/"
    for m in $members; do
        d=members/$m
        mkdir -p "$here/$d/probes" "$here/$d/episodes"
        dev copy -rlpt "dev:$there/$d/state.json" "$here/$d/"
        dev copy -rlpt "dev:$there/$d/history.jsonl" "$here/$d/" || echo "$m: no history yet"
        dev copy -rlpt "dev:$there/$d/probes/" "$here/$d/probes/" || echo "$m: no probes yet"
        dev copy -rlpt "dev:$there/$d/episodes/" "$here/$d/episodes/" || echo "$m: no episodes yet"
        paths="$paths $d/state.json $d/history.jsonl $d/probes $d/episodes"
    done
    # a running member's server log grows during its copy, which the copy then reports as an error
    dev copy -rlpt "dev:$ZHOME/logs/$run/" "$logs/" || echo "(the logs are copied as they were; one grew meanwhile)"
    compare "$there" "$here" "$paths" "$sums/records" || echo "(a file may have grown since its copy)"
    for m in $finished; do
        d=members/$m
        step=$(python3 -c 'import json, sys; s = json.load(open(sys.argv[1])); print(s["step"] * (s["status"] == "done"))' \
               "$here/$d/state.json")
        if [ "$step" -eq 0 ]; then
            echo "$m: not done in its copied state; its checkpoint stays there"
            continue
        fi
        c=$d/checkpoints/step_$(printf %06d "$step")
        mkdir -p "$here/$c"
        dev copy -rlpt "dev:$there/$c/" "$here/$c/"
        if compare "$there" "$here" "$c" "$sums/$m-checkpoint"; then
            dev bash -lc "rm -r -- '$there/$c'"
            echo "$m: $c copied here ($(du -sb "$here/$c" | cut -f1) bytes) and removed there"
        else
            echo "$m: $c stays there"
        fi
    done
    storage "$sums/du.txt"
}

session fetch
