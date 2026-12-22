#!/usr/bin/env python3
"""Copy members' records and kept adapters from Zenith to the Compute project, verified, and optionally remove from
the platform what was verified and what the engine never reads again.

  python3 scripts/zenith/export.py RUN --members m00,m01,... --revision REV [--prune]

Needs the machine running (ZGCA_INSTANCE) and runs there in the deployed tree of REV. On the machine, the engine
lists each member's files by class (`worker files`): `resume`, what resumes the member, is never copied by this tool
nor removed; `records`, what the worker never reads again, is copied and, with --prune, removed; `adapters`, kept for
later evaluation, are copied and kept. Every file is hashed on the machine, copied with `compute zenith dev copy`
into $EVOTASTE_RUNS/RUN here, and hashed again here. A record is removed only when its copy here has the machine's SHA-256
and the file on the machine still has it at the moment of removal. The project's use of personal storage is reported
before and after. An interrupted export removes nothing and is simply run again.

The machine side of the same tool (run there by the Compute side):
  python scripts/zenith/export.py manifest RUN MEMBERS     JSON: the run's directory, files with class, size, SHA-256
  python scripts/zenith/export.py prune RUN MEMBERS FILE   JSON: removes FILE's verified records (path, SHA-256)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import zenith

COPIED = ("records", "adapters")  # the classes that are exported; only records are ever removed


# --- on the machine ---

def member_files(run: str, member: str) -> dict[str, list[str]]:
    """A member's committed files by class, relative to the run's directory, as the engine lists them."""
    r = subprocess.run([sys.executable, "-m", "evotaste.worker", "files", run, "--member", member],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def run_dir(run: str) -> Path:
    return Path(os.environ["EVOTASTE_RUNS"]) / run


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def used_bytes() -> int:
    """The project's use of personal storage (everything under its home there)."""
    home = os.environ["ZENITH_HOME"]
    return int(subprocess.run(["du", "-sb", home], capture_output=True, text=True, check=True).stdout.split()[0])


def manifest(run: str, members: list[str]) -> dict:
    root, files = run_dir(run), []
    for m in members:
        for cls, paths in member_files(run, m).items():
            if cls in COPIED:
                files += [{"path": p, "class": cls, "size": (root / p).stat().st_size, "sha256": sha256(root / p)}
                          for p in paths]
    return {"run_dir": str(root), "files": files, "used_bytes": used_bytes()}


def prune(run: str, members: list[str], entries: list[dict]) -> dict:
    """Remove each entry that the engine still lists as a record and whose file still has the entry's SHA-256."""
    root = run_dir(run)
    records = {p for m in members for p in member_files(run, m).get("records", [])}
    removed, freed, refused = 0, 0, []
    for e in entries:
        path = root / e["path"]
        if e["path"] not in records or not path.is_file() or sha256(path) != e["sha256"]:
            refused.append(e["path"])
            continue
        freed += path.stat().st_size
        path.unlink()
        removed += 1
    return {"removed": removed, "freed_bytes": freed, "refused": refused, "used_bytes": used_bytes()}


# --- on the Compute side ---

def machine(revision: str, *args: str, data: list | None = None) -> dict:
    """Run this tool's machine side on the machine in the deployed tree of `revision`; its JSON answer. `data`
    reaches it as a file named by the last argument."""
    extra = []
    if data is not None:
        path = f"/dev/shm/evotaste-export-{os.getpid()}.json"
        subprocess.run(["compute", "zenith", "dev", "put", path], input=json.dumps(data), text=True, check=True)
        extra = [path]
    script = (f"source {zenith.code(revision)}/scripts/zenith/env.sh && cd {zenith.code(revision)} && "
              f"python scripts/zenith/export.py {shlex.join([*args, *extra])}")
    r = subprocess.run(["compute", "zenith", "dev", "bash", "-lc", script], capture_output=True, text=True)
    if r.returncode != 0:
        raise zenith.PlatformError(f"export on the machine failed ({r.returncode}): {r.stderr.strip()[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def copy(source: str, target: Path, paths: list[str]) -> None:
    """The listed files of the machine's directory `source` into `target`, by `compute zenith dev copy`, which checks
    afterwards that nothing differs."""
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".list") as listing:
        listing.write("".join(p + "\n" for p in paths))
        listing.flush()
        for _ in range(3):  # the connection to the machine drops now and then
            if subprocess.run(["compute", "zenith", "dev", "copy", "-rlpt", f"--files-from={listing.name}",
                               f"dev:{source}/", f"{target}/"]).returncode == 0:
                return
    raise zenith.PlatformError(f"copying {len(paths)} files from {source} failed")


def export(run: str, members: list[str], revision: str, prune_records: bool, local_runs: Path) -> int:
    found = machine(revision, "manifest", run, ",".join(members))
    files, target = found["files"], local_runs / run
    say(f"{len(files)} files ({sum(f['size'] for f in files) / 2**30:.2f} GiB) of {len(members)} members to copy; "
        f"the project uses {found['used_bytes'] / 2**30:.2f} GiB of personal storage")
    copy(found["run_dir"], target, [f["path"] for f in files])
    verified = [f for f in files if (target / f["path"]).is_file() and sha256(target / f["path"]) == f["sha256"]]
    bad = sorted({f["path"] for f in files} - {f["path"] for f in verified})
    say(f"{len(verified)} of {len(files)} files verified in {target}" + (f"; differing: {bad}" if bad else ""))
    if prune_records:
        entries = [{"path": f["path"], "sha256": f["sha256"]} for f in verified if f["class"] == "records"]
        done = machine(revision, "prune", run, ",".join(members), data=entries)
        say(f"removed {done['removed']} records ({done['freed_bytes'] / 2**30:.2f} GiB) from the platform"
            + (f"; kept, changed or no longer records: {done['refused']}" if done["refused"] else ""))
        say(f"the project uses {done['used_bytes'] / 2**30:.2f} GiB of personal storage, "
            f"{found['used_bytes'] / 2**30:.2f} GiB before")
    return 1 if bad else 0



def say(text: str) -> None:
    print(text, flush=True)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] in (["manifest"], ["prune"]):  # the machine side
        members = argv[2].split(",")
        if argv[0] == "manifest":
            print(json.dumps(manifest(argv[1], members)))
        else:
            print(json.dumps(prune(argv[1], members, json.loads(Path(argv[3]).read_text()))))
            Path(argv[3]).unlink()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--members", required=True, help="comma-separated member ids")
    ap.add_argument("--revision", required=True, help="the deployed revision whose tools run on the machine")
    ap.add_argument("--prune", action="store_true", help="remove from the platform the records verified here")
    args = ap.parse_args(argv)
    if "EVOTASTE_RUNS" not in os.environ:
        sys.exit("EVOTASTE_RUNS is not set: source scripts/env.sh")
    try:
        sys.exit(export(args.run, [m for m in args.members.split(",") if m], zenith.deployed(args.revision),
                        args.prune, Path(os.environ["EVOTASTE_RUNS"])))
    except zenith.PlatformError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
