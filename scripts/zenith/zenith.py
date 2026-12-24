#!/usr/bin/env python3
"""EvoTaste on the Zenith platform, from the Compute side, through `compute zenith` (docs/dev/ZENITH_NOTES.md).

  zenith.py deploy [COMMIT]          a commit's tracked tree (default HEAD) to <home>/code/<revision>, with REVISION
  zenith.py submit NAME --revision REV --max-jobs N [--gpus N] [--env NAME=VALUE]... -- CMD...
                                     pre-check, then submit CMD as a low-priority job of the deployed revision REV
                                     (its scripts/zenith/job.sh)
  zenith.py revisions                the deployed revisions, each with our jobs on it that have not succeeded
  zenith.py remove REV               a deployed revision's tree, refused while a job of ours needs it
  zenith.py show ID | logs ID | wait ID | cancel ID
  zenith.py machine NAME --offering ID --hours H
                                     wait up to H hours for a development machine's admission, create it once, print
                                     its ID (new_machine.sh runs its first session)

deploy needs ZGCA_INSTANCE (the running machine). Each revision has a directory of its own, so a job keeps the code it
started with when another revision is deployed. Only low-priority jobs in zone 5 without a project, of at most two
GPUs, and at most --max-jobs of ours holding or waiting for a card at once. Every deploy and every submission, with its
revision, is written to the ledger (logs/zenith/ledger.jsonl), a submission before it is sent, so that one whose
answer was lost is sent again with the same idempotency key and never becomes a second job. A cancel is written there
before it is sent too, so that a cancel whose answer was lost still keeps members.py from submitting its member again.
Only jobs whose name starts with `evotaste-` are ever cancelled.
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
from collections.abc import Container
from pathlib import Path

HOME = "/personal_fast_storage/evo-taste"  # everything of the project on the platform
IMAGE = "vemlp-cn-beijing.cr.volces.com/preset-images/pytorch:2.9.1-cu13.0.3-py3.12-ubuntu24.04"
ZONE = "5"
OFFERINGS = {1: "4t1wljq0txvl12f0s4h9r5hg9", 2: "5u5uztodd6f42r1jxrdh9lq87"}  # A100 80 GB x 1 and x 2
DATASETS = ["bnp5k86ldnxyms6ognbdjvxm5"]  # the published models and datasets at /public-dataset, read-only
PREFIX = "evotaste-"  # every job's name; no other job is ever touched
REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "logs" / "zenith" / "ledger.jsonl"  # the Compute side's record of every deploy and submission
PENDING = ("CLAIMED", "RUNNING")  # states of a creation operation that has not settled (the job may still queue)


class PlatformError(RuntimeError):
    """A call to the platform failed."""


class Refused(RuntimeError):
    """The platform's pre-check refused a job."""


def api(method: str, path: str, body: dict | None = None, key: str | None = None) -> dict:
    env = {**os.environ, **({"ZENITH_IDEMPOTENCY_KEY": key} if key else {})}
    r = subprocess.run(["compute", "zenith", "api", method, path], input=json.dumps(body) if body is not None else "",
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise PlatformError(f"{method} {path} failed ({r.returncode}): {r.stdout.strip()} {r.stderr.strip()}")
    return json.loads(r.stdout)


def code(revision: str) -> str:
    """The deployed tree of a revision (a full commit hash) on the platform."""
    return f"{HOME}/code/{revision}"


def body(name: str, revision: str, command: list[str], envs: dict[str, str] | None = None) -> dict:
    """The one definition of a job's request: the command runs in the deployed tree of `revision`. `envs` are set by
    `env` on the entrypoint, before job.sh sources env.sh, which keeps them where it has a default (for example the
    model location). The request's own `envs` field is not used: a setting sent there did not reach a job's command
    (docs/dev/ZENITH_NOTES.md)."""
    settings = shlex.join(["env", *(f"{k}={v}" for k, v in envs.items())]) + " " if envs else ""
    return {"name": name, "entrypoint": f"{settings}bash {code(revision)}/scripts/zenith/job.sh {shlex.join(command)}",
            "resource_zone": ZONE, "image_id": IMAGE, "execution_class": "low_priority", "replicas": 1,
            "mount_disk_ids": DATASETS}


def record(event: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"time": int(time.time()), **event}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def submissions() -> dict[str, dict]:
    """The ledger's submissions by idempotency key, in order: name, revision, offering, body, and `job` (the job's ID)
    once the platform's receipt came, `created` (with `http_status` and `completed_at` where recorded, see creation)
    once its creation operation settled, `cancelled` once we asked the platform to cancel it. A later `created` event
    of a job replaces an earlier one."""
    subs, by_job = {}, {}
    for e in events():
        if e["event"] == "submit":
            subs[e["key"]] = {k: e[k] for k in ("name", "revision", "offering", "body")} | {"key": e["key"]}
        elif e["event"] == "receipt":
            subs[e["key"]]["job"] = e["job"]
            by_job[e["job"]] = subs[e["key"]]
        elif e["event"] == "created" and e["job"] in by_job:
            by_job[e["job"]] |= {"created": e["state"]} | {k: e[k] for k in ("http_status", "completed_at") if k in e}
        elif e["event"] == "cancelled" and e["job"] in by_job:
            by_job[e["job"]]["cancelled"] = True
    return subs


def events() -> list[dict]:
    return [json.loads(line) for line in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def deployed(revision: str) -> str:
    """The full hash of `revision` (anything git names a commit by), which must have been deployed."""
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"],
                       capture_output=True, text=True)
    full = r.stdout.strip()
    if r.returncode != 0 or full not in live():
        raise SystemExit(f"revision {revision!r} is not deployed (zenith.py deploy)")
    return full


def live() -> list[str]:
    """The deployed revisions whose tree has not been removed since, in the order of their first deploy."""
    there = {}
    for e in events():
        if e["event"] in ("deploy", "removed"):
            there[e["revision"]] = e["event"] == "deploy"
    return [rev for rev, deployed in there.items() if deployed]


def receive(key: str) -> str:
    """Send the ledger's submission `key` (again: the same key and body give the same receipt, never a second job)
    and record its job ID."""
    s = submissions()[key]
    receipt = api("POST", f"/pt/api/compute-offerings/{s['offering']}/jobs", s["body"], key=key)
    record({"event": "receipt", "key": key, "job": receipt["operation_id"]})
    return receipt["operation_id"]


def submit_job(name: str, gpus: int, revision: str, command: list[str], envs: dict[str, str] | None = None) -> str:
    """Pre-check, record and submit one job of a deployed revision; its ID."""
    if gpus not in OFFERINGS:
        raise SystemExit(f"--gpus must be one of {sorted(OFFERINGS)}")
    if not name.startswith(PREFIX):
        raise SystemExit(f"a job's name must start with {PREFIX!r}: {name!r}")
    revision = deployed(revision)
    if gpus == 1:  # the engine starts a server only on one pinned GPU; a one-card job's only card is 0
        envs = {**(envs or {}), "CUDA_VISIBLE_DEVICES": "0"}
    request, offering = body(name, revision, command, envs), OFFERINGS[gpus]
    check = api("POST", f"/pt/api/compute-offerings/{offering}/jobs/precheck", request)
    if check.get("decision") != "allowed":
        raise Refused(f"pre-check refused {name}: {json.dumps(check, ensure_ascii=False)}")
    key = f"{name}-{secrets.token_hex(6)}"[-128:]
    record({"event": "submit", "key": key, "name": name, "revision": revision, "offering": offering, "body": request})
    return receive(key)


def our_jobs() -> dict[str, dict]:
    """The platform's record of every job of ours, by ID (all pages of the job list)."""
    jobs, page = {}, 1
    while True:
        batch = api("GET", f"/pt/api/ai/jobs?page={page}&page_size=100")["jobs"]
        jobs.update((j["id"], j) for j in batch if j["name"].startswith(PREFIX))
        if len(batch) < 100:
            return jobs
        page += 1


def settle(names: Container[str]) -> dict[str, dict]:
    """Send again every recorded submission of a job named in `names` that has no receipt, and record each of their
    creations that has settled since; the creation operations still pending, by job name."""
    pending = {}
    for key, s in submissions().items():
        if s["name"] not in names:
            continue
        if "job" not in s:
            receive(key)
        elif "created" not in s:
            if (op := operation(s["job"]))["state"] in PENDING:
                pending[s["name"]] = op
            else:
                record(creation(s["job"], op))
    return pending


def creation(job: str, op: dict) -> dict:
    """The ledger's event for a job's settled creation operation `op`: its state, its HTTP status as the platform
    reports it (null if none), which tells whose fault a failed creation is, and when it settled, in milliseconds like
    the platform's times: the operation's own `completed_at`, else the time we learned it."""
    return {"event": "created", "job": job, "state": op["state"], "http_status": op.get("http_status"),
            "completed_at": op.get("completed_at") or int(time.time() * 1000)}


def active(jobs: dict[str, dict]) -> list[str]:
    """Names of our jobs that hold or wait for a card: listed and not ended, or submitted and not yet created."""
    names = [j["name"] for j in jobs.values() if j.get("ended_at") is None]
    names += [s["name"] for s in submissions().values()  # a created job the list does not show yet counts too
              if s.get("job") not in jobs and s.get("created", "SUCCEEDED") == "SUCCEEDED"]
    return names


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
            copy = ["compute", "zenith", "dev", "copy", "-rlpt", "--delete", f"{tmp}/", f"dev:{code(rev)}/"]
            if subprocess.run(copy).returncode == 0:
                record({"event": "deploy", "revision": rev})
                print(f"deployed {rev} to {code(rev)}")
                return
        sys.exit("deploy failed")


def submit(name: str, gpus: int, revision: str, command: list[str], envs: dict[str, str], max_jobs: int) -> None:
    settle({s["name"] for s in submissions().values()})  # every job of ours counts, so every submission is settled
    if len(held := active(our_jobs())) >= max_jobs:
        sys.exit(f"{len(held)} jobs of ours hold or wait for a card, at most {max_jobs} allowed: {held}")
    print(f"job {submit_job(PREFIX + name, gpus, revision, command, envs)}")  # its creation operation's ID


def revisions() -> dict[str, list[str]]:
    """Every deployed revision, with the names of ours whose last job on it has not succeeded: a revision is removed
    only when none is listed, since the supervisor resubmits a member on its own revision."""
    jobs, last = our_jobs(), {}
    for s in submissions().values():
        last[s["name"]] = s
    used = {rev: [] for rev in live()}
    for name, s in last.items():
        if jobs.get(s.get("job"), {}).get("status") != "SUCCEEDED" and not s.get("cancelled"):
            used.setdefault(s["revision"], []).append(name)
    return used


def remove(revision: str) -> None:
    """Remove a deployed revision's tree on the platform (with the machine running), refused while a job of ours
    needs it, and record the removal: the revision is then not deployed until it is deployed again."""
    full = deployed(revision)
    if needs := revisions()[full]:
        sys.exit(f"{full} is needed by {' '.join(needs)}: not removed")
    if subprocess.run(["compute", "zenith", "dev", "bash", "-lc", f"rm -r -- {code(full)}"]).returncode != 0:
        sys.exit(f"the removal of {code(full)} failed")
    record({"event": "removed", "revision": full})
    print(f"removed {code(full)}")


def cancel(job: str) -> dict:
    """Ask the platform to stop one of our jobs, recorded before it is sent; any job whose name lacks our prefix is
    refused. A submission still in the platform's queue is not listed there yet, so the ledger names it."""
    ours = {s.get("job"): s["name"] for s in submissions().values()}
    name = ours[job] if job in ours else api("GET", f"/pt/api/ai/jobs/by-id/{job}")["job"]["name"]
    if not name.startswith(PREFIX):
        raise SystemExit(f"{job} is {name!r}, not one of ours: not cancelled")
    record({"event": "cancelled", "job": job})
    return api("POST", f"/pt/api/ai/jobs/by-id/{job}/cancel", key=f"{PREFIX}cancel-{job}")


def machine(name: str, offering: str, hours: float) -> str:
    """Create one standard development machine of `offering` in zone 5 and return its ID. Its admission (read-only)
    is checked every 15 minutes, for at most `hours`, and it is created once, on the first `allowed`. The creation is
    recorded in the ledger before it is sent, and a name the ledger already records is refused, so no name is ever
    created twice, whatever became of the first creation. The ID is read from the creation operation's instance
    record, since the machine list did not show a new machine yet when its creation had settled."""
    if any(e["event"] == "machine" and e["name"] == name for e in events()):
        raise SystemExit(f"the ledger already records a creation of {name!r}: not created again")
    check = {"workload_type": "instance", "resource_zone": ZONE, "execution_class": "standard", "storage_mode": "auto"}
    deadline = time.time() + hours * 3600
    while True:
        try:  # read-only, so a failed check is simply made again at the next round
            answer = api("POST", f"/pt/api/compute-offerings/{offering}/admission", check)
            status = f"{answer['status']} {answer.get('reason_code')}"
        except PlatformError as e:
            status = f"failed: {e}"
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} UTC admission: {status}", file=sys.stderr, flush=True)
        if status.startswith("allowed "):
            break
        if time.time() + 900 > deadline:
            raise SystemExit(f"no admission of {offering} within {hours} h: not created")
        time.sleep(900)
    body = {"name": name, "resource_zone": ZONE, "image_id": IMAGE, "storage_mode": "auto",
            "execution_class": "standard"}
    key = f"{PREFIX}machine-{name}-{secrets.token_hex(6)}"
    record({"event": "machine", "name": name, "offering": offering, "key": key, "body": body})
    op = api("POST", f"/pt/api/compute-offerings/{offering}/instances", body, key=key)["operation_id"]
    while (o := api("GET", f"/pt/api/operations/{op}")["operation"])["state"] in PENDING:
        time.sleep(5)
    if o["state"] != "SUCCEEDED":
        raise SystemExit(f"creation of {name} ended {o['state']}: {json.dumps(o, ensure_ascii=False)}")
    return api("GET", o["instance_url"])["instance"]["id"]


def operation(job: str) -> dict:
    """A job's creation operation: RUNNING while the platform queues and creates it (submission_state, queue_reason),
    then SUCCEEDED (the job exists), FAILED or UNKNOWN, with its http_status and completed_at."""
    return api("GET", f"/pt/api/operations/{job}")["operation"]


def wait(job: str) -> None:
    """Until the platform has created the job, then until the job ends (compute wait)."""
    while (state := operation(job))["state"] in PENDING:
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
    sub.add_parser("remove").add_argument("revision")
    s = sub.add_parser("submit")
    s.add_argument("name")
    s.add_argument("--revision", required=True, help="the deployed revision the job runs")
    s.add_argument("--max-jobs", type=int, required=True, help="jobs of ours that may hold or wait for a card at once")
    s.add_argument("--gpus", type=int, default=1)
    s.add_argument("--env", action="append", default=[], type=env_setting, help="NAME=VALUE set in the job")
    sub.add_parser("revisions")
    m = sub.add_parser("machine")
    m.add_argument("name")
    m.add_argument("--offering", required=True, help="a development machine's offering in zone 5")
    m.add_argument("--hours", type=float, required=True, help="how long to wait for its admission at most")
    for cmd in ("show", "logs", "wait", "cancel"):
        sub.add_parser(cmd).add_argument("id")
    args, command = ap.parse_args(argv[:cut]), argv[cut + 1:]
    if (args.cmd == "submit") != bool(command):
        ap.error("submit needs a command after --, and no other command takes one")
    return args, command


def env_setting(text: str) -> tuple[str, str]:
    name, sep, value = text.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"not NAME=VALUE: {text!r}")
    return name, value


def main() -> None:
    args, command = arguments(sys.argv[1:])
    try:
        if args.cmd == "deploy":
            deploy(args.commit)
        elif args.cmd == "submit":
            submit(args.name, args.gpus, args.revision, command, dict(args.env), args.max_jobs)
        elif args.cmd == "remove":
            remove(args.revision)
        elif args.cmd == "revisions":
            for rev, names in revisions().items():
                print(rev, " ".join(names) or "(no job of ours needs it)")
        elif args.cmd == "show":
            state = operation(args.id)
            print(json.dumps(state, ensure_ascii=False))
            if state["state"] == "SUCCEEDED":
                print(json.dumps(api("GET", f"/pt/api/ai/jobs/by-id/{args.id}"), indent=1, ensure_ascii=False))
        elif args.cmd == "logs":
            logs = api("GET", f"/pt/api/ai/jobs/by-id/{args.id}/logs?log_num=1000")
            for line in sorted(logs["lines"], key=lambda x: x["sequence"]):  # newest first as given; untrusted
                print(line["body"])
        elif args.cmd == "wait":
            wait(args.id)
        elif args.cmd == "cancel":
            print(json.dumps(cancel(args.id)))
        elif args.cmd == "machine":
            print(machine(args.name, args.offering, args.hours))
    except (PlatformError, Refused) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
