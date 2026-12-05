"""Resumable stages: a directory holding a manifest and the records of a list of jobs in chunk files.

A stage's manifest (manifest.json) holds the settings its records depend on, the versions and the content hashes of
what it read included, with its numbers of jobs and of jobs per chunk. `open_stage` writes it before any record; a
directory whose manifest differs from the one asked for is refused, by the stage itself when it is continued and by
whoever reads it, so records made under different settings are never mixed. Chunk c holds the records of jobs
c * size .. (c + 1) * size - 1 and is written atomically once all of them are made, so a stage that is killed loses at
most the chunks in flight and a restart skips the finished ones; shard i of n takes the chunks whose index is i mod n.
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import json
import logging
import os
import resource
import time
from pathlib import Path

from evotaste.records import append_jsonl, now, read_json, read_jsonl_gz, write_json, write_jsonl_gz

log = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def chunk_path(directory: Path, c: int) -> Path:
    return directory / f"chunk-{c:05d}.jsonl.gz"


def _chunks(jobs: int, size: int) -> int:
    return -(-jobs // size)


def open_stage(directory: Path, settings: dict, jobs: int, size: int) -> None:
    """Start a stage of `jobs` jobs in chunks of `size`, or continue it: an existing manifest must be this one."""
    path = directory / "manifest.json"
    settings = json.loads(json.dumps(settings))  # as it reads back
    if path.exists():
        check(directory, settings)
        stored = read_json(path)
        if (stored["jobs"], stored["chunk"]) != (jobs, size):
            raise SystemExit(f"{path}: {stored['jobs']} jobs in chunks of {stored['chunk']} recorded, {jobs} in "
                             f"chunks of {size} now")
        return
    if any(directory.glob("chunk-*.jsonl.gz")):
        raise SystemExit(f"{directory}: records without a manifest")
    write_json(path, {"settings": settings, "jobs": jobs, "chunk": size, "time": now()})


def check(directory: Path, settings: dict) -> None:
    """Refuse a stage that has not been run here, or was made under other settings."""
    path = directory / "manifest.json"
    if not path.exists():
        raise SystemExit(f"{directory}: this stage has not been run ({path.name} is missing)")
    stored = read_json(path)["settings"]
    settings = json.loads(json.dumps(settings))
    if stored != settings:
        differing = sorted(k for k in set(stored) | set(settings) if stored.get(k) != settings.get(k))
        raise SystemExit(f"{directory}: its records were made under other settings ({', '.join(differing)} differ); "
                         "they cannot be continued, mixed or read as these (use a new name)")


def todo(directory: Path, shard: str = "0/1") -> list[int]:
    """The chunks of an opened stage that shard i/n still has to make."""
    index, count = (int(x) for x in shard.split("/"))
    if not 0 <= index < count:
        raise SystemExit(f"shard {shard}: give i/n with 0 <= i < n")
    m = read_json(directory / "manifest.json")
    return [c for c in range(index, _chunks(m["jobs"], m["chunk"]), count) if not chunk_path(directory, c).exists()]


def jobs_of(directory: Path, c: int) -> range:
    """The job indices of chunk c."""
    m = read_json(directory / "manifest.json")
    return range(c * m["chunk"], min((c + 1) * m["chunk"], m["jobs"]))


def read_stage(directory: Path, settings: dict) -> list[dict]:
    """Every record of a finished stage made under `settings`, in job order; refused while chunks are missing."""
    check(directory, settings)
    missing = todo(directory)
    if missing:
        raise SystemExit(f"{directory}: {len(missing)} chunks missing (e.g. {missing[:5]}); finish the stage first")
    m = read_json(directory / "manifest.json")
    return [r for c in range(_chunks(m["jobs"], m["chunk"])) for r in read_jsonl_gz(chunk_path(directory, c))]


def run_chunks(directory: Path, chunks: list[int], generate, score) -> None:
    """Make the given chunks in order: generate(c) returns chunk c's generation results (the GPU's work),
    score(c, results) its records (the CPU's). The next chunk generates while one is scored, two in flight. One line
    per chunk is appended to timing.jsonl."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)  # two chunks in flight hold up to 1,024 connections
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(hard, 65536)), hard))

    def timed(c: int):
        t0 = time.time()
        return generate(c), t0, time.time()

    pool = concurrent.futures.ThreadPoolExecutor(2, thread_name_prefix="generate")
    try:
        pending = collections.deque((c, pool.submit(timed, c)) for c in chunks[:2])
        queue = collections.deque(chunks[2:])
        while pending:
            c, future = pending.popleft()
            results, start, end = future.result()
            if queue:
                nxt = queue.popleft()
                pending.append((nxt, pool.submit(timed, nxt)))
            t0 = time.perf_counter()
            records = score(c, results)
            write_jsonl_gz(chunk_path(directory, c), records)
            line = {"time": now(), "chunk": c, "pid": os.getpid(), "records": len(records),
                    "tokens": sum(r["completion_tokens"] for r in records), "start": round(start, 1),
                    "end": round(end, 1), "score_s": round(time.perf_counter() - t0, 1)}
            append_jsonl(directory / "timing.jsonl", line)
            log.info("chunk %d: %d records, %d tokens, generated in %.0f s (overlapping the next chunk), scored in "
                     "%.0f s", c, len(records), line["tokens"], end - start, line["score_s"])
    finally:
        pool.shutdown(wait=False, cancel_futures=True)  # an error stops the stage now, not after the chunk in flight
