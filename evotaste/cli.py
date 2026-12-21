"""What every command shares: its log file under the logs root's <name>/, the revision of the code it runs, and the
launch-time server options."""

from __future__ import annotations

import hashlib
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from evotaste import paths

log = logging.getLogger("evotaste")
_STOP_SIGNAL: str | None = None


def _stop(signum, _frame) -> None:
    global _STOP_SIGNAL
    _STOP_SIGNAL = signal.Signals(signum).name
    log.warning("received %s; stopping", _STOP_SIGNAL)
    sys.exit(128 + signum)  # run finally-blocks: stop vLLM, clean /dev/shm


def setup_logging(name: str, label: str) -> Path:
    path = paths.logs() / name / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers = [logging.FileHandler(path), logging.StreamHandler()]
    for h in handlers:
        h.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, _stop)
    return path


def logged(command, *args):
    """Run a command, and return what it returns, so that whatever ends it lands in its log file: the traceback of an
    exception, or the signal that stopped it (a deliberate stop is then distinguishable from a crash)."""
    try:
        return command(*args)
    except SystemExit as e:
        if _STOP_SIGNAL:
            log.warning("stopped by %s", _STOP_SIGNAL)
        elif e.code not in (None, 0):
            log.error("exiting: %s", e.code, exc_info=True)
        raise
    except BaseException:
        log.critical("terminated by an exception", exc_info=True)
        raise


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True)


def revision(name: str) -> str:
    """The commit of the code that runs. In a git checkout: HEAD, with `-dirty` when tracked files differ from it;
    then the diff is kept as <logs>/<name>/uncommitted-<hash>.patch and logged, so that what ran can be reconstructed.
    Elsewhere (a deployed tree): the hash the deploy wrote to the file REVISION at the tree's root. Neither is an
    error."""
    try:
        head = _git("rev-parse", "HEAD")
    except FileNotFoundError:  # no git on this machine
        head = None
    if head is None or head.returncode != 0:
        path = Path("REVISION")
        value = path.read_text().strip() if path.is_file() else ""
        if not value:
            raise SystemExit("the code's revision is unknown: this is neither a git checkout nor a tree with a "
                             "REVISION file at its root")
        return value
    head = head.stdout.decode().strip()
    files = _git("status", "--porcelain", "--untracked-files=no").stdout.decode().splitlines()
    if not files:
        return head
    diff = _git("diff", "HEAD").stdout
    digest = hashlib.sha256(diff).hexdigest()
    path = paths.logs() / name / f"uncommitted-{digest[:12]}.patch"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(diff)
    log.warning("working tree dirty: %s; git diff HEAD sha256 %s (saved to %s)", [f.strip() for f in files], digest,
                path)
    return head + "-dirty"


def server_options(parser) -> None:
    """Launch-time overrides of the server settings; they change memory footprint and speed, never results."""
    parser.add_argument("--kv-cache", help="vLLM KV budget for this process, e.g. 12G")
    parser.add_argument("--max-loras", type=int, help="adapters per vLLM batch")
    parser.add_argument("--gpu-memory-utilization", type=float, help="vLLM's startup free-memory check")


def server_overrides(args) -> dict:
    overrides = {k: v for k, v in (("kv_cache", args.kv_cache), ("max_loras", args.max_loras),
                                   ("gpu_memory_utilization", args.gpu_memory_utilization)) if v is not None}
    if overrides.get("max_loras", 1) < 1 or not 0 < overrides.get("gpu_memory_utilization", 0.5) <= 1:
        raise SystemExit("--max-loras must be >= 1 and --gpu-memory-utilization in (0, 1]")
    return overrides
