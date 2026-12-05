"""Sandboxed execution of model-written Python (host.py: the sandboxes and their pool; supervisor.py: what runs
inside one). Shared infrastructure: the open-task harness and the phase instrument both run programs through it.

    run_python(code, *, stdin, files, timeout_s, memory_mb) -> Result    one job in the calling thread's sandbox
    pool()                                                               the process's sandbox threads
"""

from evotaste.sandbox.host import WORKERS, Result, pool, run_python

__all__ = ["WORKERS", "Result", "pool", "run_python"]
