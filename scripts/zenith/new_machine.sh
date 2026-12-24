#!/usr/bin/env bash
# A new development machine of ours and its first session, from the Compute side:
#   bash scripts/zenith/new_machine.sh NAME OFFERING HOURS
# zenith.py machine waits up to HOURS for the offering's admission and creates the machine once. The machine runs from
# its creation, so the stop timer is armed at once. The first session records our jobs at the creation and ten minutes
# later (whether the platform stopped a job of ours meanwhile), measures personal storage, and stops the machine.
set -u
[ $# -eq 3 ] || { echo "usage: $0 NAME OFFERING HOURS" >&2; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
id=$(python3 scripts/zenith/zenith.py machine "$1" --offering "$2" --hours "$3") || exit 1
created=$(date +%s)
export ZGCA_INSTANCE=$id
source scripts/zenith/session.sh || exit 1
stop_timer
echo "created $1: $id"
our_jobs() {  # our jobs that hold or wait for a card, or ended within the last hour
    python3 -c '
import sys, time; sys.path.insert(0, "scripts/zenith"); import zenith
t = lambda ms: time.strftime("%H:%M:%S", time.gmtime(ms / 1000)) if ms else "-"
for k, v in zenith.our_jobs().items():
    if v.get("ended_at") is None or v["ended_at"] / 1000 > time.time() - 3600:
        print(v["name"], k, v["status"], "created", t(v["created_at"]), "ended", t(v.get("ended_at")))'
}
echo "== our jobs at the creation, $(date -u +%T)"
our_jobs
for i in $(seq 120); do [ "$(compute zenith instance state "$id")" = RUNNING ] && break; sleep 5; done
echo "== storage, $(date -u +%T)"
storage "logs/zenith/$1-du.txt" || echo "the storage measure failed"
left=$((created + 600 - $(date +%s)))
[ $left -le 0 ] || sleep $left
echo "== our jobs ten minutes after the creation, $(date -u +%T)"
our_jobs
stopped
