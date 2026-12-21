#!/usr/bin/env bash
# The pilot's readiness check in a Zenith job, run through job.sh from the code directory:
#   bash scripts/zenith/readiness.sh LOCAL_JSON
# The 27B's weights are fetched into the model store and verified (weights.py), and the 27B then answers a few
# prompts from the fetched copy. Meanwhile the CPUs compute the reference values and the reference programs' scores of
# every family that may be run (equivalence.py), under the pinned OpenBLAS kernel and without it, and compare them with
# LOCAL_JSON, the same computed on the Compute side. Standard output, which the platform's job log shows, holds the
# summary; the full output is in $JOB_OUTPUT.
set -u
local_json="$1"
model=Qwen3.8-27B-FP8
out="$JOB_OUTPUT"
status=0
echo "== $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-), $(nproc) CPUs," \
    "$(df -h --output=size /dev/shm | tail -1) /dev/shm"
start=$(date +%s)
gpu() {  # the weights, then a short generation; its own summary in gpu.log
    python scripts/zenith/weights.py ensure "$model" > "$out/weights.log" 2>&1
    local weights=$?
    echo "weights.py exit $weights after $(( $(date +%s) - start )) s: $(tail -1 "$out/weights.log")"
    [ "$weights" = 0 ] || return 1
    CUDA_VISIBLE_DEVICES=0 python scripts/zenith/gpu_check.py --model "$model" --steps server --kv-cache 8G \
        --conversations 8 --max-tokens 256 --out "$out/generation.jsonl" > "$out/generation.log" 2>&1
    local generation=$?
    echo "gpu_check.py exit $generation after $(( $(date +%s) - start )) s"
    cat "$out/generation.jsonl" 2>/dev/null || tail -5 "$out/generation.log"
    return "$generation"
}
gpu > "$out/gpu.log" 2>&1 &
gpu_pid=$!
echo "== equivalence, pinned kernel, against the Compute side"
if python scripts/zenith/equivalence.py compute "$out/pinned.json" --builders 32 > "$out/pinned.log" 2>&1; then
    python scripts/zenith/equivalence.py compare "$local_json" "$out/pinned.json" || status=1
else
    tail -3 "$out/pinned.log"
    status=1
fi
echo "== equivalence, unpinned kernel (reference values only), against the Compute side: what the pin changes"
if env -u OPENBLAS_CORETYPE python scripts/zenith/equivalence.py compute "$out/unpinned.json" --unpinned --no-scores \
        --builders 32 > "$out/unpinned.log" 2>&1; then
    python scripts/zenith/equivalence.py compare "$local_json" "$out/unpinned.json"
else
    tail -3 "$out/unpinned.log"
    status=1
fi
echo "== equivalence done after $(( $(date +%s) - start )) s; weights and generation"
wait "$gpu_pid" || status=1
cat "$out/gpu.log"
echo "readiness status $status"
exit "$status"
