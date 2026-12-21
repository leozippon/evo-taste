#!/usr/bin/env bash
# The pilot's readiness check in a Zenith job, run through job.sh from the code directory:
#   bash scripts/zenith/readiness.sh LOCAL_JSON
# While the 27B's weights are fetched into the model store and verified (weights.py), the CPUs compute the reference
# values and the reference programs' scores of every family that may be run (equivalence.py), under the pinned OpenBLAS
# kernel and without it, and compare them with LOCAL_JSON, the same computed on the Compute side. Then the 27B answers
# a few prompts from the fetched copy. Standard output, which the platform's job log shows, holds the summary; the full
# output is in $JOB_OUTPUT.
set -u
local_json="$1"
model=Qwen3.8-27B-FP8
out="$JOB_OUTPUT"
status=0
echo "== $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-), $(nproc) CPUs," \
    "$(df -h --output=size /dev/shm | tail -1) /dev/shm"
start=$(date +%s)
python scripts/zenith/weights.py ensure "$model" > "$out/weights.log" 2>&1 &
weights=$!
echo "== equivalence, pinned kernel, against the Compute side"
if python scripts/zenith/equivalence.py compute "$out/pinned.json" > "$out/pinned.log" 2>&1; then
    python scripts/zenith/equivalence.py compare "$local_json" "$out/pinned.json" || status=1
else
    tail -3 "$out/pinned.log"
    status=1
fi
echo "== equivalence, unpinned kernel (reference values only), against the Compute side: what the pin changes"
if env -u OPENBLAS_CORETYPE python scripts/zenith/equivalence.py compute "$out/unpinned.json" --unpinned --no-scores \
        > "$out/unpinned.log" 2>&1; then
    python scripts/zenith/equivalence.py compare "$local_json" "$out/unpinned.json"
else
    tail -3 "$out/unpinned.log"
    status=1
fi
echo "== weights (equivalence done after $(( $(date +%s) - start )) s)"
wait "$weights"
weights_status=$?
echo "weights.py exit $weights_status after $(( $(date +%s) - start )) s"
tail -3 "$out/weights.log"
if [ "$weights_status" = 0 ]; then
    echo "== generation by the 27B from the fetched copy"
    CUDA_VISIBLE_DEVICES=0 python scripts/zenith/gpu_check.py --model "$model" --steps server --kv-cache 8G \
        --conversations 8 --max-tokens 256 --out "$out/generation.jsonl" > "$out/generation.log" 2>&1 \
        || { tail -5 "$out/generation.log"; status=1; }
    cat "$out/generation.jsonl" 2>/dev/null
else
    status=1
fi
echo "readiness status $status"
exit "$status"
