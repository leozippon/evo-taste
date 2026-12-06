#!/usr/bin/env bash
# Keep the workers of a run alive on a shared machine.
#
#   scripts/supervise_run.sh runs/<name>
#
# Reads small files under logs/<name>/ on every pass, so they can be edited while it runs:
#   lists          one comma-separated member list per line; each list is one worker
#   gpus           the GPU indices this run may use, space-separated (required: no other card is ever taken); a worker
#                  whose model profile needs two cards takes pairs written as one entry, e.g. `2,7 0,6` (server on the
#                  first card, trainer on the second)
#   worker-args    extra arguments for `worker run` (optional), e.g. --checkpoint-every 5
#   need-free-mib  optional; free memory a card must have before a worker is started on it (default 40000)
#   upgrade-after  optional; workers started before this file was last touched are stopped right after their
#                  next checkpoint, and so restart on the current code and arguments without losing steps
#   stalled        written by the supervisor: the lists it no longer starts (below); remove a line to resume it
#
# The members can be regrouped while the run trains (one worker of many members on one card, later several workers on
# several cards): rewrite `lists` (and `gpus`, `worker-args`). A live worker whose list is no longer in `lists` is
# stopped right after its next checkpoint of all its members, and only then are its members started under their new
# lists, so nothing committed is lost and no two workers ever want the same member.
#
# A list whose members are not all finished and that has no live worker is started on an allowed GPU with enough
# free memory. Other users' jobs land on our cards without warning and kill a worker by exhausting memory; the
# worker is resumable, so the supervisor starts it again, elsewhere if need be. It does not do so without end: a
# list that has been restarted three times in a row without a newly committed step or probe of any of its members
# is written to `stalled` and left alone, with a line in the log, so that a fault that repeats (a bug, a step of
# the training stream that is not built, a sandbox that stays undecided) does not burn a card unattended.
# Run from the repository root after `source scripts/env.sh`. Stop with SIGTERM; workers keep running.
set -uo pipefail

run=$1
name=$(basename "$run")
dir="logs/$name"
log="$dir/supervisor.log"
here=$(pwd -P)  # as /proc gives a worker's directory: links resolved
restarts=3  # restarts in a row without progress after which a list is left alone
declare -A seen_ckpt started_at idle

say() { echo "$(date '+%F %T') $*" | tee -a "$log"; }


finished() {  # every member of the list has completed its course or has failed (a failed member is never restarted)
  python3 - "$run" "$1" <<'EOF'
import json, os, sys
run, members = sys.argv[1], sys.argv[2].split(",")
def done(m):
    p = os.path.join(run, "members", m, "state.json")
    return os.path.exists(p) and json.load(open(p))["status"] in ("done", "failed")
sys.exit(0 if all(done(m) for m in members) else 1)
EOF
}

progress() {  # what the list's members have committed: their steps and probes, summed
  python3 - "$run" "$1" <<'EOF'
import json, os, sys
run, members = sys.argv[1], sys.argv[2].split(",")
total = 0
for m in members:
    p = os.path.join(run, "members", m, "state.json")
    if os.path.exists(p):
        state = json.load(open(p))
        total += state["step"] + len(state["probes"])
print(total)
EOF
}

min_ckpt() {  # the least committed step of the list's members that are still on their course (-1: not started)
  python3 - "$run" "$1" <<'EOF'
import json, os, sys
run, members = sys.argv[1], sys.argv[2].split(",")
steps = []
for m in members:
    p = os.path.join(run, "members", m, "state.json")
    state = json.load(open(p)) if os.path.exists(p) else {"status": "new", "step": -1}
    if state["status"] not in ("done", "failed"):  # a finished member's step never moves again
        steps.append(state["step"])
print(min(steps, default=0))
EOF
}

my_gpus() {  # the CUDA_VISIBLE_DEVICES of our workers (a card, or a pair)
  for pid in $(pgrep -u "$USER" -f "^python -m evotaste.worker run "); do
    tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p'
  done
}

live_workers() {  # "pid list" of every live worker of this run, started in this directory
  for pid in $(pgrep -u "$USER" -f "^python -m evotaste.worker run $run --members "); do
    [ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" = "$here" ] || continue  # another checkout's run of the same name
    echo "$pid $(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | grep -A1 -x -e --members | tail -n 1)"
  done
}

worker_pid() { live_workers | awk -v list="$1" '$2 == list { print $1; exit }'; }

pick_gpu() {
  local busy taken; busy=" $(my_gpus | tr ',\n' '  ') "  # the cards our workers hold
  for g in $(cat "$dir/gpus"); do
    taken=0
    for c in ${g//,/ }; do case "$busy" in *" $c "*) taken=1 ;; esac; done
    [ "$taken" = 1 ] && continue
    need_free_mib=$(cat "$dir/need-free-mib" 2>/dev/null || echo 40000)
    ok=1  # every card of the entry needs the free memory
    for c in ${g//,/ }; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$c" 2>/dev/null | tr -d ' ')
      if [ -z "$free" ] || [ "$free" -lt "$need_free_mib" ]; then ok=0; fi
    done
    if [ "$ok" = 1 ]; then echo "$g"; return; fi
  done
}

# SIGTERM ends a worker as soon as Python regains control. If a blocking call holds it for two minutes, its server is
# stopped, and if it still lives after that it is killed.
stop_worker() {
  local pid=$1
  kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 1 24); do kill -0 "$pid" 2>/dev/null || return 0; sleep 5; done
  pkill -TERM -P "$pid" 2>/dev/null; sleep 15
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null
}

for f in lists gpus; do  # the cards are never guessed
  [ -s "$dir/$f" ] || { echo "$dir/$f is missing or empty: write the member lists and the cards this run may use" >&2; exit 1; }
done
say "supervisor started for $run"
while true; do
  held=" "  # members of live workers whose list is no longer in `lists`: not started elsewhere until those are gone
  while read -r pid members; do
    [ -z "$pid" ] && continue
    grep -qxF -- "$members" "$dir/lists" && continue
    ck=$(min_ckpt "$members")
    if [ -n "${seen_ckpt[$pid]:-}" ] && [ "$ck" -gt "${seen_ckpt[$pid]}" ]; then
      say "stopping pid $pid at checkpoint $ck: its list is no longer in lists ($members)"
      stop_worker "$pid"
    else
      seen_ckpt[$pid]=$ck
      held="$held${members//,/ } "
    fi
  done < <(live_workers)
  while read -r members; do
    [ -z "$members" ] && continue
    for m in ${members//,/ }; do case "$held" in *" $m "*) continue 2 ;; esac; done
    pid=$(worker_pid "$members")
    if [ -n "$pid" ]; then
      if [ -f "$dir/upgrade-after" ]; then
        started=$(stat -c %Y "/proc/$pid" 2>/dev/null || echo 0)
        flagged=$(stat -c %Y "$dir/upgrade-after")
        ck=$(min_ckpt "$members")
        key="$pid"
        if [ "$started" -lt "$flagged" ]; then
          if [ -n "${seen_ckpt[$key]:-}" ] && [ "$ck" -gt "${seen_ckpt[$key]}" ]; then
            say "stopping pid $pid at checkpoint $ck for upgrade: $members"
            stop_worker "$pid"
            sleep 5
            pid=""  # restart this list at once, before a waiting list can take its card
          else
            seen_ckpt[$key]=$ck
          fi
        fi
      fi
      [ -n "$pid" ] && continue
    fi
    finished "$members" && continue
    grep -qxF -- "$members" "$dir/stalled" 2>/dev/null && continue
    gpu=$(pick_gpu)
    if [ -z "$gpu" ]; then continue; fi
    now=$(progress "$members")
    if [ "${started_at[$members]:-}" = "$now" ]; then idle[$members]=$(( ${idle[$members]:-0} + 1 )); else idle[$members]=0; fi
    if [ "${idle[$members]}" -gt "$restarts" ]; then
      echo "$members" >> "$dir/stalled"
      say "NOT started again: $members was restarted $restarts times in a row without a newly committed step or probe. Read its worker logs; to resume, remove its line from $dir/stalled"
      continue
    fi
    started_at[$members]=$now
    args=$(cat "$dir/worker-args" 2>/dev/null || true)
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$gpu nohup python -m evotaste.worker run "$run" --members "$members" $args \
      > /dev/null 2>> "$dir/stderr-gpu$gpu.log" &
    say "started pid $! on gpu $gpu ($args): $members"
    sleep 20
  done < "$dir/lists"
  sleep 60
done
