# Source from any directory before every run:  source scripts/env.sh
# Activates the uv venv, loads .env (tokens) and points all caches at /Data2.
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || return 1
set -a
source "$_root/.env" || { set +a; return 1; }
set +a
# The home disk is nearly full: library and package caches are shared on /Data2 outside the repo.
export HF_HOME=/Data2/lzp/hf-home
export UV_CACHE_DIR=/Data2/lzp/uv-cache
# Models are directories of the machine's shared model store (configs/models.yaml): nothing is fetched from a hub.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
# Host-side reference programs must run as programs do in the sandbox, which fixes the hash seed at 0: a problem's
# reference values would otherwise depend on the process. evotaste.open_tasks.problems refuses to build under any
# other value; child processes inherit it from here.
export PYTHONHASHSEED=0
# FlashInfer JIT-compiles kernels on vLLM's first start. Build them with the CUDA 13 toolkit that matches torch (cu130)
# and the driver (13.2); the nvcc first on the default PATH is CUDA 12.8 and links a second CUDA runtime.
export CUDA_HOME=/usr/local/cuda-13.2
export PATH=$CUDA_HOME/bin:$PATH
source "$_root/.venv/bin/activate" || return 1
unset _root
