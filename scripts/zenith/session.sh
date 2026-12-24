# Sourced by the session scripts (fetch_members.sh, fetch_evaluation.sh, new_machine.sh) on the Compute side: one
# session on a machine of ours, the instance ZGCA_INSTANCE names (refused when unset), from the repository's root.
# `session WORK` arms the stop timer, starts the machine, runs the function WORK with -e, and always stops the machine;
# its status is WORK's. The stop timer, a detached process, stops the machine STOP_AFTER_S after it was armed, should
# the session itself not get to its stop; it is cancelled only once the machine is seen stopped.
: "${ZGCA_INSTANCE:?set ZGCA_INSTANCE to a machine of ours}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
ZHOME=$(python3 -c 'import sys; sys.path.insert(0, "scripts/zenith"); import zenith; print(zenith.HOME)') || exit 1
QUOTA_GIB=100 FLOOR_GIB=3  # personal storage's quota, and the free space below which no member is submitted
STOP_AFTER_S=2700  # 45 minutes: a session's copies and measures took 5 to 25 minutes

dev() { timeout 900 compute zenith dev "$@"; }

compare() {  # compare THERE HERE PATHS OUT: SHA-256 lists of the files under PATHS on both sides; 0 when identical
    dev bash -lc "cd '$1' && find $3 -type f 2>/dev/null | sort | xargs -r sha256sum" > "$4.there"
    (cd "$2" && find $3 -type f 2>/dev/null | sort | xargs -r sha256sum) > "$4.here"
    if [ -s "$4.here" ] && cmp -s "$4.there" "$4.here"; then
        echo "identical on both sides: $(wc -l < "$4.here") files under $3"
        return 0
    fi
    echo "not identical: $3 (see $4.there and $4.here)"
    return 1
}

storage() {  # storage OUT: du of every top-level directory of personal storage and of ours, and the quota's free space
    # two runs of du: within one, a directory already counted under its parent is not listed again
    dev bash -lc "du -sb $ZHOME/*; du -sb $(dirname "$ZHOME")/*/" > "$1"
    cat "$1"
    awk -v quota="$QUOTA_GIB" -v floor="$FLOOR_GIB" '$2 ~ /\/$/ {used += $1} END {free = quota - used / 2^30
        printf "storage: used %.2f GiB, free %.2f GiB of %d%s\n", used / 2^30, free, quota,
               free < floor ? ", below the floor: submit no member" : ""}' "$1"
}

stop_timer() {  # sets timer to the PID of the detached process that stops the machine in STOP_AFTER_S
    # a script's background process leads no process group, so setsid runs bash itself in a new session: $! is the
    # session's leader, and the timer outlives a kill of the caller's process group
    setsid bash -c "sleep $STOP_AFTER_S; echo \"stop timer: stopping $ZGCA_INSTANCE at \$(date -u +%T)\";
        compute zenith instance stop $ZGCA_INSTANCE" < /dev/null &  # it writes to the session's own output
    timer=$!
    echo "stop timer armed: the machine is stopped at $(date -u -d "+$STOP_AFTER_S sec" +%T) UTC at the latest"
}

stopped() {  # stop the machine, and cancel the stop timer once the machine is seen stopped
    compute zenith instance stop "$ZGCA_INSTANCE"
    echo "stop exit $? $(date -u +%T)"
    if [ "$(compute zenith instance state "$ZGCA_INSTANCE")" = STOPPED ]; then
        kill -- -"$timer" && echo "machine stopped, stop timer cancelled"
    else
        echo "the machine is not seen stopped: the stop timer stays"
        return 1
    fi
}

session() {
    echo "session start $(date -u +%T)"
    stop_timer
    (
        set -e
        compute zenith instance start "$ZGCA_INSTANCE"
        echo "machine running $(date -u +%T)"
        "$@"
    )
    local status=$?
    echo "work exit $status $(date -u +%T)"
    stopped || return 1
    return "$status"
}
