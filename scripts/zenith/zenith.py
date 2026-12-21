#!/usr/bin/env python3
"""EvoTaste on the Zenith platform, from the Compute side, through `compute zenith` (docs/dev/ZENITH_NOTES.md).

  zenith.py deploy [COMMIT]                    a commit's tracked tree (default HEAD) to <home>/code, with REVISION
  zenith.py submit NAME [--gpus N] -- CMD...   pre-check, then submit CMD as a low-priority job (scripts/zenith/job.sh)
  zenith.py show ID | logs ID | wait ID | cancel ID

deploy needs ZGCA_INSTANCE (the running machine). Only low-priority jobs in zone 5 without a project, of at most two
GPUs, one at a time: submit refuses while an evotaste job is still active.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HOME = "/personal_fast_storage/evo-taste"  # everything of the project on the platform
IMAGE = "vemlp-cn-beijing.cr.volces.com/preset-images/pytorch:2.9.1-cu13.0.3-py3.12-ubuntu24.04"
ZONE = "5"
OFFERINGS = {1: "4t1wljq0txvl12f0s4h9r5hg9", 2: "5u5uztodd6f42r1jxrdh9lq87"}  # A100 80 GB x 1 and x 2
DATASETS = ["bnp5k86ldnxyms6ognbdjvxm5"]  # the published models and datasets at /public-dataset, read-only
PREFIX = "evotaste-"  # every job's name
REPO = Path(__file__).resolve().parents[2]


def api(method: str, path: str, body: dict | None = None, key: str | None = None) -> dict:
    env = {**os.environ, **({"ZENITH_IDEMPOTENCY_KEY": key} if key else {})}
    r = subprocess.run(["compute", "zenith", "api", method, path], input=json.dumps(body) if body is not None else "",
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.exit(f"{method} {path} failed ({r.returncode}): {r.stderr.strip() or r.stdout.strip()}")
    return json.loads(r.stdout)


def body(name: str, command: list[str]) -> dict:
    """The one definition of a job's request."""
    return {"name": name, "entrypoint": f"bash {HOME}/code/scripts/zenith/job.sh {shlex.join(command)}",
            "resource_zone": ZONE, "image_id": IMAGE, "execution_class": "low_priority", "replicas": 1,
            "mount_disk_ids": DATASETS}


def deploy(commit: str) -> None:
    """Copy the commit's tracked files, never the working tree, and its full hash in REVISION."""
    rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", f"{commit}^{{commit}}"],
                         capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.Popen(["git", "-C", str(REPO), "archive", rev], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", tmp], stdin=archive.stdout, check=True)
        if archive.wait() != 0:
            sys.exit("git archive failed")
        Path(tmp, "REVISION").write_text(rev + "\n")
        for _ in range(3):  # the connection to the machine drops now and then
            copy = ["compute", "zenith", "dev", "copy", "-rlpt", "--delete", f"{tmp}/", f"dev:{HOME}/code/"]
            if subprocess.run(copy).returncode == 0:
                print(f"deployed {rev} to {HOME}/code")
                return
        sys.exit("deploy failed")


def submit(name: str, gpus: int, command: list[str]) -> None:
    if gpus not in OFFERINGS:
        sys.exit(f"--gpus must be one of {sorted(OFFERINGS)}")
    active = [j for j in api("GET", "/pt/api/ai/jobs?page=1&page_size=100")["jobs"]
              if j["name"].startswith(PREFIX) and j.get("ended_at") is None]
    if active:
        sys.exit(f"an evotaste job is still active: {[(j.get('id'), j['name'], j['status']) for j in active]}")
    request = body(PREFIX + name, command)
    offering = OFFERINGS[gpus]
    check = api("POST", f"/pt/api/compute-offerings/{offering}/jobs/precheck", request)
    if check.get("decision") != "allowed":
        sys.exit(f"pre-check refused: {json.dumps(check)}")
    key = f"{PREFIX}{name}-{secrets.token_hex(6)}"
    print(f"submitting with idempotency key {key} (reuse it to retry an uncertain submission)", flush=True)
    receipt = api("POST", f"/pt/api/compute-offerings/{offering}/jobs", request, key=key)
    print(f"job {receipt['operation_id']}")  # the creation operation's ID, the job's from the start


def operation(job: str) -> dict:
    """A job's creation operation: RUNNING while the platform queues and creates it (submission_state, queue_reason),
    then SUCCEEDED (the job exists), FAILED or UNKNOWN."""
    return api("GET", f"/pt/api/operations/{job}")["operation"]


def wait(job: str) -> None:
    """Until the platform has created the job, then until the job ends (compute wait)."""
    while (state := operation(job))["state"] in ("CLAIMED", "RUNNING"):
        time.sleep(30)
    if state["state"] != "SUCCEEDED":
        sys.exit(f"creation of {job} ended {state['state']}: {json.dumps(state, ensure_ascii=False)}")
    os.execvp("compute", ["compute", "wait", "zenith", "--id", job])


def arguments(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """The tool's own arguments and, for submit, the job's command: everything after the first `--`, so that no
    option of the tool can end up in the job's command or the other way round."""
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("deploy").add_argument("commit", nargs="?", default="HEAD")
    s = sub.add_parser("submit")
    s.add_argument("name")
    s.add_argument("--gpus", type=int, default=1)
    for cmd in ("show", "logs", "wait", "cancel"):
        sub.add_parser(cmd).add_argument("id")
    args, command = ap.parse_args(argv[:cut]), argv[cut + 1:]
    if (args.cmd == "submit") != bool(command):
        ap.error("submit needs a command after --, and no other command takes one")
    return args, command


def main() -> None:
    args, command = arguments(sys.argv[1:])
    if args.cmd == "deploy":
        deploy(args.commit)
    elif args.cmd == "submit":
        submit(args.name, args.gpus, command)
    elif args.cmd == "show":
        state = operation(args.id)
        print(json.dumps(state, ensure_ascii=False))
        if state["state"] == "SUCCEEDED":
            print(json.dumps(api("GET", f"/pt/api/ai/jobs/by-id/{args.id}"), indent=1, ensure_ascii=False))
    elif args.cmd == "logs":
        logs = api("GET", f"/pt/api/ai/jobs/by-id/{args.id}/logs?log_num=1000")
        for line in logs["lines"]:  # untrusted output of the job
            print(line["body"])
    elif args.cmd == "wait":
        wait(args.id)
    elif args.cmd == "cancel":
        print(json.dumps(api("POST", f"/pt/api/ai/jobs/by-id/{args.id}/cancel", key=f"{PREFIX}cancel-{args.id}")))


if __name__ == "__main__":
    main()
