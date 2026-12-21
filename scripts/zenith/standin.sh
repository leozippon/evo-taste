#!/usr/bin/env bash
# A harmless stand-in for a member's worker, run through job.sh by `members.py --stand-in`, to exercise jobs, the
# supervisor and resubmission on the platform without a model:
#   bash scripts/zenith/standin.sh RUN MEMBER
# Prints three step commits as the worker does, a little apart, and exits 0. A member whose id ends in `-fails-once`
# exits 3 after its first step on its first job instead, remembered in $EVOTASTE_RUNS/RUN/MEMBER.failed-once.
set -u
run="$1"
member="$2"
mark="$EVOTASTE_RUNS/$run/$member.failed-once"
for step in 1 2 3; do
    echo "member $member committed step $step of 3"
    if [ "$step" = 1 ] && [[ "$member" == *-fails-once ]] && [ ! -e "$mark" ]; then
        mkdir -p "$(dirname "$mark")" && touch "$mark"
        echo "stand-in: failing once on purpose"
        exit 3
    fi
    sleep 20
done
