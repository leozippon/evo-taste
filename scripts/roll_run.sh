#!/usr/bin/env bash
# Restart a run's workers at a checkpoint every <steps> steps, so that a worker's host memory, which creeps up as it
# trains (about half a gigabyte a step with seventeen adapters), starts afresh.
#
#   scripts/roll_run.sh runs/<name> <steps>
#
# Each time every member still on its course has committed another <steps> steps, it touches
# logs/<name>/upgrade-after: the supervisor then stops each worker right after its next checkpoint and starts it
# again, and nothing is lost. It writes a line for every action to logs/<name>/chain.log and ends when every member
# is done or failed. Run from the repository root; POLL is the seconds between looks (default 60).
set -uo pipefail

run=$1 every=$2
name=$(basename "$run")
dir="logs/$name"
poll=${POLL:-60}
. "$(dirname "$0")/run_state.sh"  # finished, min_ckpt, everyone

next=$every
until finished "$(everyone)"; do
  step=$(min_ckpt "$(everyone)")
  if [ "$step" -ge "$next" ]; then
    touch "$dir/upgrade-after"
    echo "$(date '+%F %T') roll: upgrade-after touched at step $step" >> "$dir/chain.log"
    next=$(( (step / every + 1) * every ))
  fi
  sleep "$poll"
done
