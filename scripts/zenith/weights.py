"""A model's weights for a Zenith job: verified against the repository's manifest, fetched first where allowed.

  python scripts/zenith/weights.py ensure MODEL
  python scripts/zenith/weights.py top-up MODEL

The copy is $EVOTASTE_MODELS/MODEL. Every file of configs/weights/MODEL/SHA256SUMS must be there with that SHA-256,
and nothing else may be. ZENITH_MODEL_SOURCE says what may be done about a copy that does not match:
`modelscope` fetches each missing or differing file (from configs/weights/MODEL/ when the repository holds it, else
from ModelScope without credentials, in parallel, with retries), `none` changes nothing (a published or prepared
copy). `ensure` exits 0 only when the whole copy matches, so a job's work never starts on other weights.

With ZENITH_MODEL_CACHE_GIB in the job's request, $ZENITH_HOME/models-cache/MODEL keeps some or all files of the
manifest on personal storage: `ensure` first copies the files the cache holds into the copy, and `top-up`, run after
`ensure` has succeeded, adds files of the verified copy to the cache, largest first, while the cache stays within
that many GiB. Without the variable neither command reads or writes the cache.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELSCOPE = {"Qwen3.8-27B-FP8": "Qwen/Qwen3.8-27B-FP8"}  # where the files the repository does not hold come from
URL = "https://modelscope.cn/models/{repo}/resolve/master/{name}"
CONNECTIONS = 8
ATTEMPTS = 3  # downloads of one file whose content does not match before giving up
CURL = ["curl", "-sS", "-f", "-L", "--retry", "10", "--retry-all-errors", "--retry-delay", "5", "-C", "-"]
CACHE_BUDGET = "ZENITH_MODEL_CACHE_GIB"
STALE = 3600  # seconds after which a top-up's lock it has not refreshed is a stopped job's (one file takes minutes)


def manifest(spec: Path) -> dict[str, str]:
    """{file name: SHA-256} of a model's manifest (sha256sum format)."""
    entries = {}
    for line in (spec / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        entries[name] = digest
    return entries


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def differences(copy: Path, want: dict[str, str]) -> tuple[list[str], list[str]]:
    """(the manifest's files that are missing or differ, files of the copy that the manifest does not name). A
    download in progress (`.<name>.part`, kept to be resumed) is neither."""
    present = {p.name for p in copy.iterdir() if not (p.name.startswith(".") and p.name.endswith(".part"))} \
        if copy.is_dir() else set()
    with concurrent.futures.ThreadPoolExecutor(CONNECTIONS) as pool:  # hashlib releases the GIL on large reads
        ok = dict(zip(want, pool.map(lambda n: n in present and (copy / n).is_file()
                                     and sha256(copy / n) == want[n], want)))
    return sorted(n for n in want if not ok[n]), sorted(present - set(want))


def fetch(name: str, copy: Path, spec: Path, digest: str, url: str) -> None:
    """One file into the copy, written aside and renamed only once its SHA-256 matches."""
    part = copy / f".{name}.part"
    for _ in range(ATTEMPTS):
        if (spec / name).is_file():
            shutil.copyfile(spec / name, part)
        else:
            subprocess.run([*CURL, "-o", str(part), url.format(name=name)], check=False)
        if part.is_file() and sha256(part) == digest:
            os.replace(part, copy / name)
            return
        part.unlink(missing_ok=True)  # a resumed download of a changed file stays wrong: start over
    raise RuntimeError(f"{name}: no copy with the manifest's SHA-256 after {ATTEMPTS} attempts")


def ensure(model: str, copy: Path, source: str, spec: Path, url: str | None = None, cache: Path | None = None) -> None:
    want = manifest(spec)
    seeded = seed(cache, copy, want) if cache else set()
    if seeded:
        print(f"weights {model}: {len(seeded)} files copied from {cache}", flush=True)
    missing, extra = differences(copy, want)
    for name in seeded.intersection(missing):  # fetched again below, and a bad file does not stay in the cache
        (cache / name).unlink(missing_ok=True)
        print(f"weights {model}: {name} from the cache differs from the manifest; removed from the cache", flush=True)
    if extra:
        raise SystemExit(f"{copy}: files the manifest does not name: {extra}")
    if not missing:
        print(f"weights {model}: {len(want)} files verified at {copy}", flush=True)
        return
    if source != "modelscope":
        raise SystemExit(f"{copy}: {len(missing)} of {len(want)} files missing or different from the manifest "
                         f"{missing[:5]}, and ZENITH_MODEL_SOURCE={source!r} allows no fetch")
    url = url or URL.format(repo=MODELSCOPE[model], name="{name}")
    copy.mkdir(parents=True, exist_ok=True)
    print(f"weights {model}: fetching {len(missing)} files to {copy}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(CONNECTIONS) as pool:
        failed = [str(e) for e in pool.map(lambda n: _try(fetch, n, copy, spec, want[n], url), missing) if e]
    if failed:
        raise SystemExit("weights fetch failed:\n  " + "\n  ".join(failed))
    missing, extra = differences(copy, want)
    if missing or extra:
        raise SystemExit(f"{copy}: still differs from the manifest after the fetch: {missing + extra}")
    print(f"weights {model}: {len(want)} files fetched and verified at {copy}", flush=True)


def _try(fn, *args) -> Exception | None:
    try:
        fn(*args)
    except Exception as e:
        return e
    return None


def seed(cache: Path, copy: Path, want: dict[str, str]) -> set[str]:
    """Copies the cache's files of the manifest that the copy lacks into the copy; returns their names. A file is in
    the cache only once its top-up renamed it there, so a copy that was stopped midway is never seeded."""
    names = {n for n in want if (cache / n).is_file() and not (copy / n).exists()}
    copy.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copyfile(cache / name, copy / name)
    return names


def top_up(copy: Path, cache: Path, want: dict[str, str], budget: int) -> list[str] | None:
    """Adds files of the verified copy to the cache, largest first, each written aside and renamed, while the cache
    stays within `budget` bytes; returns the names added, or None when another job's top-up holds the lock."""
    cache.mkdir(parents=True, exist_ok=True)
    lock = cache / ".lock"
    if not _lock(lock):
        return None
    try:
        for part in cache.glob(".*.part"):  # left by a top-up that was stopped
            part.unlink()
        used = sum(p.stat().st_size for p in cache.iterdir() if not p.name.startswith("."))
        added = []
        for name in sorted((n for n in want if not (cache / n).exists()), key=lambda n: -(copy / n).stat().st_size):
            size = (copy / name).stat().st_size
            if used + size > budget:
                continue
            os.utime(lock)  # still alive
            part = cache / f".{name}.part"
            shutil.copyfile(copy / name, part)
            os.replace(part, cache / name)
            used += size
            added.append(name)
        return added
    finally:
        os.rmdir(lock)


def _lock(lock: Path) -> bool:
    """Takes the cache's lock directory: when it is free, or when its holder has not refreshed it for STALE seconds
    (a stopped job). Of several jobs that find a stale lock, only the one that moves it aside takes it."""
    try:
        os.mkdir(lock)
        return True
    except FileExistsError:
        pass
    try:
        if time.time() - lock.stat().st_mtime < STALE:
            return False
        aside = lock.with_name(f".lock.stale-{uuid.uuid4().hex}")
        os.rename(lock, aside)
        os.rmdir(aside)
        os.mkdir(lock)
        return True
    except (FileNotFoundError, FileExistsError):
        return False


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("ensure", "top-up"):
        sys.exit(__doc__)
    model = sys.argv[2]
    spec = REPO / "configs" / "weights" / model
    if not (spec / "SHA256SUMS").is_file():
        sys.exit(f"no manifest for {model} in {spec}")
    copy = Path(os.environ["EVOTASTE_MODELS"]) / model
    cache = budget = None
    if CACHE_BUDGET in os.environ:
        try:
            budget = int(float(os.environ[CACHE_BUDGET]) * 2**30)
        except ValueError:
            budget = -1
        if budget < 0:
            sys.exit(f"{CACHE_BUDGET}={os.environ[CACHE_BUDGET]!r} is not a number of GiB")
        cache = Path(os.environ["ZENITH_HOME"]) / "models-cache" / model
    if sys.argv[1] == "ensure":
        ensure(model, copy, os.environ["ZENITH_MODEL_SOURCE"], spec, cache=cache)
        return
    if cache is None:
        sys.exit(f"top-up needs {CACHE_BUDGET}")
    added = top_up(copy, cache, manifest(spec), budget)
    print(f"weights {model}: another job is topping up {cache}" if added is None else
          f"weights {model}: {len(added)} files added to {cache}", flush=True)


if __name__ == "__main__":
    main()
