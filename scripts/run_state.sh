# What a run's members have committed, as the operating scripts read it. Sourced: the caller sets $run (the run
# directory) and $dir (its control files, logs/<name>). `finished`, `progress` and `min_ckpt` take a comma-separated
# list of member ids.

finished() {  # every member has completed its course or has failed (a failed member is never started again)
  python3 - "$run" "$1" <<'EOF'
import json, os, sys
run, members = sys.argv[1], sys.argv[2].split(",")
def done(m):
    p = os.path.join(run, "members", m, "state.json")
    return os.path.exists(p) and json.load(open(p))["status"] in ("done", "failed")
sys.exit(0 if all(done(m) for m in members) else 1)
EOF
}

progress() {  # what the members have committed: their steps and probes, summed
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

min_ckpt() {  # the least committed step of the members that are still on their course (-1: not started)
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

everyone() { tr ',' '\n' < "$dir/lists" | sed '/^$/d' | paste -sd, -; }  # all members of the run's lists, as one list
