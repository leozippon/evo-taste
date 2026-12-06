#!/usr/bin/env bash
# Regroup a training run over more cards once they are released to it, with nobody at the keyboard.
#
#   scripts/hand_over.sh runs/<name> <released-file> "<cards>"
#
# <cards> are the cards the release adds, e.g. "0 1". Until <released-file> exists nothing is written, so the
# supervisor keeps to the cards of logs/<name>/gpus. Once it exists, the released cards with room for a worker
# (logs/<name>/need-free-mib free, the threshold the supervisor applies; required here) join `gpus`, and the members
# are regrouped into as many workers as the run then has cards: `worker-args.<n>` and `lists.<n>`, prepared beside
# the control files for every n that can come about, become `worker-args` and `lists`, the cards and arguments
# first and the lists last. The supervisor does the rest: it stops a worker whose list is gone right after its next
# checkpoint and starts the new lists. A released card without room is left out, since a worker could not start
# there and its members would wait while the others train; when it has room, regroup by hand. While no released
# card has room, this waits for one.
#
# Every action is a line in logs/<name>/chain.log. It ends with logs/<name>/hand-over.done when every member that
# was still on its course is two steps further (the step its old worker finished, and one under its new worker) or
# finished, and with logs/<name>/hand-over.failed, the reason in it, when what was prepared is incomplete, the run
# has stalled, no supervisor is running (in these cases no control file is written), or the members are not that
# far after GIVE_UP seconds (default four hours). Run from the repository root after `source scripts/env.sh`; POLL
# is the seconds between looks (default 60).
set -uo pipefail

run=$1 released=$2 cards=$3
name=$(basename "$run")
dir="logs/$name"
here=$(pwd -P)
poll=${POLL:-60}
. "$(dirname "$0")/run_state.sh"  # finished, min_ckpt, everyone

say() { echo "$(date '+%F %T') hand-over: $*" | tee -a "$dir/chain.log"; }

end() {  # done|failed, why
  say "$1: $2"
  echo "$(date '+%F %T') $2" > "$dir/hand-over.$1"
  if [ "$1" = done ]; then exit 0; else exit 1; fi
}

members() { tr ',' '\n' < "$1" | sed '/^$/d' | sort; }  # the member ids of a lists file

free_mib() {  # the least free memory of an entry's cards (a two-card worker's entry is a pair)
  local c free least=
  for c in ${1//,/ }; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$c" 2>/dev/null | tr -d ' ')
    [[ "$free" =~ ^[0-9]+$ ]] || { echo 0; return; }
    if [ -z "$least" ] || [ "$free" -lt "$least" ]; then least=$free; fi
  done
  echo "${least:-0}"
}

supervised() {  # a supervisor of this run is running in this directory
  local pid
  for pid in $(pgrep -u "$USER" -f "supervise_run\.sh $run\$"); do
    [ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" = "$here" ] && return 0
  done
  return 1
}

put() {  # content, control file: never seen half written
  printf '%s\n' "$1" > "$dir/$2.new" && mv "$dir/$2.new" "$dir/$2" || end failed "could not write $dir/$2"
  say "$2: $(echo $1)"
}

rm -f "$dir/hand-over.done" "$dir/hand-over.failed"
[ -s "$dir/need-free-mib" ] || end failed "$dir/need-free-mib is missing: the memory a worker needs is not guessed"
need=$(cat "$dir/need-free-mib")
before=$(wc -w < "$dir/gpus")
for k in $(seq 1 "$(wc -w <<< "$cards")"); do  # every regrouping that can come about is prepared, and complete
  n=$((before + k))
  [ -f "$dir/worker-args.$n" ] || end failed "$dir/worker-args.$n is missing"
  [ -f "$dir/lists.$n" ] && [ "$(members "$dir/lists.$n")" = "$(members "$dir/lists")" ] \
    || end failed "$dir/lists.$n must hold exactly the members of $dir/lists"
  [ "$(sed '/^$/d' "$dir/lists.$n" | wc -l)" -eq "$n" ] || end failed "$dir/lists.$n must hold $n lists, one a card"
done

say "waiting for $released; then the cards of '$cards' with $need MiB free join '$(echo $(cat "$dir/gpus"))' for $run"
told=
while true; do
  finished "$(everyone)" && end done "every member is finished: nothing to hand over"
  if [ -e "$released" ]; then
    room= out= seen=
    for c in $cards; do
      free=$(free_mib "$c")
      seen="$seen $c: $free MiB;"
      if [ "$free" -ge "$need" ]; then room="$room $c"; else out="$out $c"; fi
    done
    [ -n "$room" ] && break
    [ -n "$told" ] || say "$released exists, but no released card has $need MiB free ($seen): waiting for room"
    told=1
  fi
  sleep "$poll"
done

say "$released exists; free memory:$seen a worker needs $need MiB: joining:$room${out:+, left out:$out}"
[ -s "$dir/stalled" ] && end failed "the run has stalled ($(paste -sd' ' "$dir/stalled")): nothing was written"
supervised || end failed "no supervisor of $run is running in $here to act on new lists: nothing was written"
least=$(min_ckpt "$(everyone)")
gpus="$(echo $(cat "$dir/gpus"))$room"
n=$(wc -w <<< "$gpus")
put "$gpus" gpus
put "$(cat "$dir/worker-args.$n")" worker-args
put "$(cat "$dir/lists.$n")" lists
say "the supervisor regroups after the next checkpoint; the least step of the members on their course is $least"

give_up=$(( $(date +%s) + ${GIVE_UP:-14400} ))
while true; do
  sleep "$poll"
  [ -s "$dir/stalled" ] && end failed "after the regrouping the supervisor left a list alone \
($(paste -sd' ' "$dir/stalled")): read $dir/supervisor.log"
  if finished "$(everyone)" || [ "$(min_ckpt "$(everyone)")" -ge $((least + 2)) ]; then
    end done "$n workers on gpus $gpus; every member on its course has passed step $((least + 1))"
  fi
  [ "$(date +%s)" -ge "$give_up" ] && end failed "the lists are written, but the least step is \
$(min_ckpt "$(everyone)") (it was $least): read $dir/supervisor.log"
done
