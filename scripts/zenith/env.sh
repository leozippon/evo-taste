# Source on the Zenith machine or in a job before every command:  source <home>/code/scripts/zenith/env.sh
# The project's home on the platform is three levels up from here (docs/dev/ZENITH_NOTES.md); caches stay off it.
ZENITH_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)" || return 1
export ZENITH_HOME
# The driver supports CUDA 12.2; torch's CUDA 13 runs on the image's forward-compatibility libraries.
export CUDA_HOME=/usr/local/cuda-13.0
export LD_LIBRARY_PATH="$CUDA_HOME/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$CUDA_HOME/bin:$PATH"
# Compiled kernels and other caches live in memory and are rebuilt in every new container.
export XDG_CACHE_HOME=/dev/shm/evotaste-cache HF_HOME=/dev/shm/evotaste-cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONHASHSEED=0
# The OpenBLAS kernel of every scored or compared computation: the constant OPENBLAS_CORETYPE of
# evotaste/sandbox/host.py, which the sandbox gives every program and the engine requires for building problems.
export OPENBLAS_CORETYPE=Haswell
# Processes here run as root without namespaces: programs run in the chroot sandbox (evotaste/sandbox/chroot.py).
export EVOTASTE_SANDBOX=chroot
# The engine's places (evotaste/paths.py): runs, results and logs on personal storage, adapters handed to the server
# in memory.
export EVOTASTE_RUNS="$ZENITH_HOME/runs" EVOTASTE_RESULTS="$ZENITH_HOME/results" EVOTASTE_LOGS="$ZENITH_HOME/logs"
export EVOTASTE_HANDOFF=/dev/shm/evotaste-handoff
# Where the models are, one directory per model, and what scripts/zenith/weights.py may do about a copy that is not
# there or differs: `modelscope` fetches it, `none` only verifies it. A job's request may set either to use another
# copy, for example a published one on the read-only disk with ZENITH_MODEL_SOURCE=none.
export EVOTASTE_MODELS="${EVOTASTE_MODELS:-/dev/shm/models}" ZENITH_MODEL_SOURCE="${ZENITH_MODEL_SOURCE:-modelscope}"
# The project is not installed in the environment: its code is imported from the deployed tree.
export PYTHONPATH="$ZENITH_HOME/code"
source "$ZENITH_HOME/venv/bin/activate" || return 1
