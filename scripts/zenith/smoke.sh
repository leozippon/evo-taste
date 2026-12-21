#!/usr/bin/env bash
# The smoke check of a Zenith job (or machine), run through job.sh from the code directory:
#   bash scripts/zenith/smoke.sh [MODEL_DIR]
# What the container offers, the chroot sandbox's tests and one family's reference programs scored in it, the GPU
# through the CUDA 13 compatibility path, and a short generation by the engine's vLLM server (default model: a small
# published one, read-only).
set -u
model="${1:-/public-dataset/Models/Qwen/Qwen3.5-0.8B}"
status=0
echo "== container"
id; uname -r; nproc; free -g | head -2; grep -E "^(CapEff|Seccomp|NoNewPrivs)" /proc/self/status
unshare --user true 2>&1 | head -1
df -h / /dev/shm /personal_fast_storage /public_fast_storage /public-dataset 2>&1
ls -ld /personal_fast_storage/evo-taste /usr/local/cuda-13.0/compat
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "== sandbox"
python -m pytest -q -p no:cacheprovider tests/test_sandbox_chroot.py || status=1
python -m evotaste.open_tasks.selftest --families knapsack --draws 1 || status=1
echo "== gpu"
python -c "import torch; x = torch.randn(4096, 4096, device='cuda'); torch.cuda.synchronize()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), float((x @ x).abs().sum()) > 0)" || status=1
echo "== generation"
CUDA_VISIBLE_DEVICES=0 python scripts/zenith/gpu_check.py --model-dir "$model" --steps server --kv-cache 8G \
    --conversations 8 --max-tokens 256 --out "${JOB_OUTPUT:-/dev/shm}/smoke-generation.jsonl" || status=1
echo "smoke status $status"
exit "$status"
