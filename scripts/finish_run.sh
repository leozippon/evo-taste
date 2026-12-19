#!/usr/bin/env bash
# What follows a run's last step, with nobody at the keyboard: the harvest's two evaluations, the run report and the
# ranking.
#
#   scripts/finish_run.sh runs/<name> <samples>
#
# Waits until every member of logs/<name>/lists is done or failed. Then, in this order and each tried twice at most:
#   final   base,population@<training.steps> with <samples> samples on the fixed problems, tag `final`
#   early   population@<probes.every>, the same way, tag `early`
#   report  the run report, to results/<name>/run-report.txt
#   rank    harvest rank --tag final --early-tag early, which writes docs/harvest/<name>.yaml
# A run of baselines only has no early harvest: it skips `early` and ranks without --early-tag. An evaluation goes
# through scripts/run_eval.sh with one shard per card of logs/<name>/gpus as it is then, and takes no other card. It
# stops there: committing the manifest and opening the blind families (`harvest blind`) are steps
# somebody takes. It also stops when logs/<name>/stalled has a line while members are unfinished, and when a stage
# has failed twice.
#
# Every action is a line in logs/<name>/chain.log, and the stages' own output follows this script's. It ends with
# logs/<name>/finish.done or logs/<name>/finish.failed, the reason in it. Run from the repository root after
# `source scripts/env.sh`; POLL is the seconds between looks (default 60).
set -uo pipefail

run=$1 samples=$2
name=$(basename "$run")
dir="logs/$name"
poll=${POLL:-60}
scripts=$(dirname "$0")
. "$scripts/run_state.sh"  # finished, everyone

say() { echo "$(date '+%F %T') finish: $*" | tee -a "$dir/chain.log"; }

end() {  # done|failed, why
  say "$1: $2"
  echo "$(date '+%F %T') $2" > "$dir/finish.$1"
  if [ "$1" = done ]; then exit 0; else exit 1; fi
}

stage() {  # name, command: twice at most
  local what=$1 attempt
  shift
  for attempt in 1 2; do
    say "$what, attempt $attempt: $*"
    if "$@"; then say "$what: finished"; return; fi
    say "$what: failed"
  done
  end failed "$what failed twice: stopped there; read this script's output and the stage's log in $dir"
}

evaluation() {  # tag, adapters: one shard per card of the run
  local gpus
  gpus=$(tr ',\n' '  ' < "$dir/gpus")
  GPUS=$gpus "$scripts/run_eval.sh" "$run" "$1" "$2" "$samples" "$(wc -w <<< "$gpus")" \
    && [ -f "$run/eval/$1/summary.json" ]
}

report() {
  mkdir -p "results/$name" && python -m evotaste.method.run_report "$run" > "results/$name/run-report.txt.new" \
    && mv "results/$name/run-report.txt.new" "results/$name/run-report.txt"
}

rank() { python -m evotaste.harvest rank "$run" --tag final "$@" && [ -f "docs/harvest/$name.yaml" ]; }

rm -f "$dir/finish.done" "$dir/finish.failed"
read -r steps every ranked < <(python - "$run/config.yaml" <<'EOF'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
print(cfg["training"]["steps"], cfg["probes"]["every"],
      sum(m.get("role", "member") == "member" for m in cfg["members"]))
EOF
)
[ -n "${ranked:-}" ] || end failed "could not read training.steps, probes.every and members from $run/config.yaml"
early=()  # a run of baselines only ranks nothing, so it has no early harvest
evaluations="final (base,population@$steps)"
if [ "$ranked" -gt 0 ]; then
  early=(--early-tag early)
  evaluations+=" and early (population@$every)"
fi

say "waiting for every member of $run to be done or failed; then $evaluations with $samples samples, the run \
report and harvest rank"
until finished "$(everyone)"; do
  [ -s "$dir/stalled" ] && end failed "the run has stalled ($(paste -sd' ' "$dir/stalled")): nothing was \
evaluated; read $dir/supervisor.log"
  sleep "$poll"
done
say "every member is done or failed"
stage final evaluation final "base,population@$steps"
if [ "$ranked" -gt 0 ]; then stage early evaluation early "population@$every"; fi
stage report report
stage rank rank "${early[@]}"
end done "docs/harvest/$name.yaml is written and not committed; the blind families are not opened"
