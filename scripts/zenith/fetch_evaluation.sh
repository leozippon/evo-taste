#!/usr/bin/env bash
# One session on our setup machine: copy an evaluation's results here and measure personal storage; nothing is
# removed on the platform, and the machine is always stopped.
#   ZGCA_INSTANCE=<machine> bash scripts/zenith/fetch_evaluation.sh RUN TAG
# Into runs/RUN/ it copies config.yaml, prepared.json, problems/ and eval/TAG/, and the run's engine logs into
# logs/zenith/RUN-logs/, then compares SHA-256 lists of the copied run files on both sides.
set -u
[ $# -eq 2 ] || { echo "usage: ZGCA_INSTANCE=<machine> $0 RUN TAG" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/session.sh" || exit 1
run=$1 tag=$2
there=$ZHOME/runs/$run here=runs/$run logs=logs/zenith/$run-logs sums=logs/zenith/ops/$run-sums

fetch() {
    mkdir -p "$here/problems" "$here/eval/$tag" "$logs" "$sums"
    dev copy -rlpt "dev:$there/config.yaml" "$here/"
    dev copy -rlpt "dev:$there/prepared.json" "$here/"
    dev copy -rlpt "dev:$there/problems/" "$here/problems/"
    dev copy -rlpt "dev:$there/eval/$tag/" "$here/eval/$tag/"
    dev copy -rlpt "dev:$ZHOME/logs/$run/" "$logs/"
    compare "$there" "$here" "config.yaml prepared.json problems eval/$tag" "$sums/eval-$tag"
    storage "$sums/du.txt"
}

session fetch
