#!/usr/bin/env bash
# One session on our setup machine: copy a training run's records and kept adapters here, free personal storage of
# what is safe here, and measure it; the machine is always stopped.
#   ZGCA_INSTANCE=<machine> bash scripts/zenith/fetch_members.sh RUN MEMBERS [ENDED]
# MEMBERS and ENDED are comma-separated member ids. Into runs/RUN/ it copies config.yaml, prepared.json, problems/,
# base/ and per member state.json (first), history.jsonl, probes/ and episodes/, and the run's engine logs into
# logs/zenith/RUN-logs/, then compares SHA-256 lists of the copied run files on both sides. Each kept adapter there
# (adapters/step_*) is copied here and removed there once its copy has the same SHA-256. An ENDED member has its resume
# checkpoints removed there, only when it will not run again (done in its copied state, or its last job cancelled by
# us), no job of it holds or waits for a card, and no kept adapter of it is left there.
# Sourced with the same arguments, it defines fetch for a session of the caller's own instead of running one.
set -u
[ $# -ge 2 ] && [ $# -le 3 ] || { echo "usage: ZGCA_INSTANCE=<machine> $0 RUN MEMBERS [ENDED]" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/session.sh" || exit 1
run=$1 members=${2//,/ } ended=${3:-}
ended=${ended//,/ }
there=$ZHOME/runs/$run here=runs/$run logs=logs/zenith/$run-logs sums=logs/zenith/ops/$run-sums

ended_member() {  # ended_member MEMBER: 0 when the member will not run again and no job of it holds or waits for a card
    python3 - "$run" "$1" "$here/members/$1/state.json" <<'EOF'
import json, sys
sys.path.insert(0, "scripts/zenith")
import members, zenith
run, member, state = sys.argv[1:]
name = members.job_name(run, member)
jobs, subs = zenith.our_jobs(), [s for s in zenith.submissions().values() if s["name"] == name]
final = json.load(open(state))["status"] == "done" or bool(subs and subs[-1].get("cancelled"))
busy = [j["id"] for j in jobs.values() if j["name"] == name and j.get("ended_at") is None]
busy += [s.get("job") for s in subs if s.get("job") not in jobs
         and ("job" not in s or zenith.operation(s["job"])["state"] in (*zenith.PENDING, "SUCCEEDED"))]
if not final or busy:
    sys.exit(f"{member}: " + ("not done and not cancelled by us" if not final else f"jobs hold or wait: {busy}"))
EOF
}

fetch() {
    local paths="config.yaml prepared.json problems base" m d a left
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
    for m in $members; do  # a kept adapter is written aside and renamed, so one named step_* is whole
        d=members/$m
        for a in $(dev bash -lc "cd '$there/$d/adapters' 2>/dev/null && ls -d step_*" || true); do
            mkdir -p "$here/$d/adapters/$a"
            dev copy -rlpt "dev:$there/$d/adapters/$a/" "$here/$d/adapters/$a/"
            if compare "$there" "$here" "$d/adapters/$a" "$sums/$m-$a"; then
                dev bash -lc "rm -r -- '$there/$d/adapters/$a'"
                echo "$m: adapters/$a copied here ($(du -sb "$here/$d/adapters/$a" | cut -f1) bytes) and removed there"
            else
                echo "$m: adapters/$a stays there"
            fi
        done
    done
    for m in $ended; do
        d=members/$m
        left=$(dev bash -lc "cd '$there/$d/adapters' 2>/dev/null && ls -d step_*" || true)
        if [ -n "$left" ]; then
            echo "$m: kept adapters still there ($left); its resume checkpoints stay"
        elif ended_member "$m"; then
            dev bash -lc "du -sb '$there/$d/checkpoints' && rm -r -- '$there/$d/checkpoints'"
            echo "$m: resume checkpoints removed there"
        else
            echo "$m: its resume checkpoints stay"
        fi
    done
    storage "$sums/du.txt"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then  # sourced, it returns 0 with fetch defined
    session fetch
fi
