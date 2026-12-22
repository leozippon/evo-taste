#!/usr/bin/env bash
# Build or update the Python environment on the Zenith machine from a deployed revision's uv.lock:
#   bash <home>/code/<revision>/scripts/zenith/setup_env.sh
# uv and a uv-managed CPython go to <home>/tools and <home>/python, the environment to <home>/venv. The lock's wheels
# are installed by hash from a PyPI mirror (the platform reaches no PyPI host, and `uv sync` only fetches the lock's
# own URLs); nothing is cached on personal storage.
set -euo pipefail
code="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ZENITH_HOME="$(cd "$code/../.." && pwd)"
UV_VERSION=0.13.7
PYTHON_VERSION=3.12.16
INDEX=https://mirrors.aliyun.com/pypi/simple/  # the platform's own mirror lacks recent releases
export UV_PYTHON_INSTALL_DIR="$ZENITH_HOME/python" UV_PYTHON_INSTALL_MIRROR=https://registry.npmmirror.com/-/binary/python-build-standalone
export UV_CACHE_DIR=/dev/shm/evotaste-uv-cache UV_LINK_MODE=copy UV_NO_CONFIG=1
export UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=8 UV_CONCURRENT_DOWNLOADS=4  # the machine's link is slow and drops
trap 'rm -rf "$UV_CACHE_DIR" /dev/shm/evotaste-requirements.txt' EXIT
uv="$ZENITH_HOME/tools/uv/bin/uv"
if [ "$("$uv" --version 2>/dev/null | cut -d' ' -f2)" != "$UV_VERSION" ]; then
    rm -rf "$ZENITH_HOME/tools/uv"
    PIP_NO_CACHE_DIR=1 python3 -m pip install -q --target "$ZENITH_HOME/tools/uv" "uv==$UV_VERSION"
fi
"$uv" python install --no-bin "$PYTHON_VERSION"
cd "$code"
"$uv" export --frozen --no-emit-project --format requirements.txt -o /dev/shm/evotaste-requirements.txt >/dev/null
[ -x "$ZENITH_HOME/venv/bin/python" ] || "$uv" venv --python "$PYTHON_VERSION" "$ZENITH_HOME/venv"
"$uv" pip sync --python "$ZENITH_HOME/venv/bin/python" --index-url "$INDEX" --require-hashes --compile-bytecode \
    /dev/shm/evotaste-requirements.txt
du -sb "$ZENITH_HOME/tools" "$ZENITH_HOME/python" "$ZENITH_HOME/venv"
