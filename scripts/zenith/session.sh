# Sourced by the session scripts (fetch_members.sh, fetch_evaluation.sh) on the Compute side: one session on our setup
# machine, the instance ZGCA_INSTANCE names (refused when unset), from the repository's root. `session WORK` starts
# the machine, runs the function WORK with -e, and always stops the machine; its status is WORK's.
: "${ZGCA_INSTANCE:?set ZGCA_INSTANCE to our setup machine}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1
ZHOME=$(python3 -c 'import sys; sys.path.insert(0, "scripts/zenith"); import zenith; print(zenith.HOME)') || exit 1
QUOTA_GIB=100 FLOOR_GIB=3  # personal storage's quota, and the free space below which no member is submitted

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

session() {
    echo "session start $(date -u +%T)"
    (
        set -e
        compute zenith instance start "$ZGCA_INSTANCE"
        echo "machine running $(date -u +%T)"
        "$@"
    )
    local status=$?
    echo "work exit $status $(date -u +%T)"
    compute zenith instance stop "$ZGCA_INSTANCE"
    echo "stop exit $? $(date -u +%T)"
    compute zenith instance state "$ZGCA_INSTANCE"
    return "$status"
}
