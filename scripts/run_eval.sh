#!/usr/bin/env bash
# Run one evaluation as shards spread over the allowed GPUs that have room, and wait for all of them.
#
#   GPUS="1 2 3" scripts/run_eval.sh runs/<name> <tag> <adapters> <samples> <shards>
#
# GPUS (required) lists the cards this project may use; no other card is ever taken. An evaluation shard only needs
# a vLLM server, so it can share a card with another job. Shards are placed one per allowed card with at least
# NEED_FREE_MIB free (default 27000: the 4B's server takes 26.3 GB with its 12 GiB cache and 17 adapter slots; the
# 27B's needs 42000) that does not already host one of our workers or shards; shards that find no card wait. A shard
# that dies is started again, up to six times: an evaluation is resumable, so it makes only the chunks still missing.
# Exits 0 when every shard has finished cleanly. SERVER_ARGS adds launch-time server overrides (e.g.
# "--kv-cache 9G"); by default the model profile's settings apply. Run from the repository root after
# `source scripts/env.sh`.
set -uo pipefail

run=$1 tag=$2 adapters=$3 samples=$4 shards=$5
allowed=${GPUS:?set GPUS to the cards this project may use, e.g. GPUS=\"1 2 3\"}
allowed=" ${allowed//,/ } "
name=$(basename "$run")
dir="logs/$name"
log="$dir/eval-$tag.log"
need_free_mib=${NEED_FREE_MIB:-27000}
server_args=${SERVER_ARGS-}
mkdir -p "$dir"
declare -A pid_of gpu_of done_ok tries

say() { echo "$(date '+%F %T') $*" | tee -a "$log"; }

busy_gpus() {  # cards hosting one of our workers or evaluation shards
  for pid in $(pgrep -u "$USER" -f "^python -m evotaste\.(worker|evaluate) run "); do
    tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p'
  done
}

pick_gpu() {
  local busy; busy=" $(busy_gpus | tr ',\n' '  ') "  # a two-card worker holds both its cards
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | while IFS=', ' read -r g free; do
    case "$allowed" in *" $g "*) ;; *) continue ;; esac  # not one of this project's cards
    case "$busy" in *" $g "*) continue ;; esac
    if [ "$free" -ge "$need_free_mib" ]; then echo "$g"; return; fi
  done
}

launch() {
  local i=$1 gpu=$2
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$gpu nohup python -m evotaste.evaluate run "$run" --adapters "$adapters" --samples "$samples" \
    --shard "$i/$shards" --tag "$tag" $server_args > /dev/null 2>> "$dir/eval-stderr-gpu$gpu.log" &
  pid_of[$i]=$!; gpu_of[$i]=$gpu; tries[$i]=$(( ${tries[$i]:-0} + 1 ))
  say "shard $i/$shards on gpu $gpu pid ${pid_of[$i]} (attempt ${tries[$i]})"
}

say "evaluation tag $tag: $shards shards, $samples samples of $adapters"
while true; do
  remaining=0
  for i in $(seq 0 $((shards - 1))); do
    [ -n "${done_ok[$i]:-}" ] && continue
    remaining=$((remaining + 1))
    pid=${pid_of[$i]:-}
    if [ -n "$pid" ]; then
      if kill -0 "$pid" 2>/dev/null; then continue; fi
      if wait "$pid"; then
        done_ok[$i]=1; remaining=$((remaining - 1)); say "shard $i finished"; continue
      fi
      say "shard $i died (attempt ${tries[$i]})"
      if [ "${tries[$i]}" -ge 6 ]; then say "shard $i failed too often; giving up"; exit 1; fi
      pid_of[$i]=""
    fi
    gpu=$(pick_gpu)
    [ -z "$gpu" ] && continue
    launch "$i" "$gpu"
    sleep 30
  done
  [ "$remaining" -eq 0 ] && break
  sleep 30
done
say "all $shards shards finished"
