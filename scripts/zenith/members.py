#!/usr/bin/env python3
"""Keep one low-priority one-card job per member of a run, or per shard of an evaluation, on Zenith until every one
is done.

  python3 scripts/zenith/members.py RUN --members m00,m01,... --revision REV --max-jobs N [--max-failures K]
                                    [--env NAME=VALUE]... [--stand-in]
  python3 scripts/zenith/members.py RUN --shards N --revision REV --max-jobs N [--max-failures K]
                                    [--env NAME=VALUE]... -- EVALUATION-ARGS...

Member M of run RUN is the job `evotaste-RUN-M`, which runs `python -m evotaste.worker run RUN --member M` through
scripts/zenith/engine.sh, or with --stand-in a harmless stand-in that needs no model (scripts/zenith/standin.sh). With
--shards, shard i is the job `evotaste-RUN-shard<i>`, which runs `python -m evotaste.evaluate run RUN EVALUATION-ARGS
--shard i/N` through engine.sh; an evaluation resumes by chunks, so a shard is kept alive the way a member is. Below,
a member is either. One OS process reads the platform's job list every POLL_S seconds and acts on how each member's
last job ended:

- done (the worker exited 0: the member is done or ended by the run's own rules): never submitted again;
- failed (the worker exited non-zero, our fault): submitted again, until K failures in a row, then left with a message;
- stopped by the platform: submitted again; stopped because we cancelled it: left;
- any other end, or a submission the platform could not create: left with a message for a person to look at.

A stop by the platform after less than QUICK_S of running is a quick stop. After the k-th quick stop in a row, the
next job waits min(BACKOFF_S * 2**(k-1), BACKOFF_MAX_S) from that stop's end, logged once when the wait starts; a job
that ran QUICK_S or more, whatever its end, resets the count. The count and the times come from the platform's job
list and the ledger, so a restarted supervisor keeps the same wait.

Every job it submits runs --revision, a deployed revision, and the ledger records each job's revision: during a run
whose environment is fixed, its supervisor is always started with that run's revision. A new job is submitted only
while fewer than N jobs of its own members hold or wait for a card (another supervisor's jobs do not count), whatever
the low-priority share: a job held beyond the share can be stopped by the platform, but only jobs that wait show that
the share has grown. Every waiting job's queue reason is logged when it changes, and so is the share a reason reports.
Everything it knows comes from the platform and the ledger of zenith.py, so it can be stopped and started again at
any time. It exits when
no member has anything left to wait for: 0 when all are done, else 1 with each other member's reason.
"""

from __future__ import annotations

import argparse
import re
import sys
import time

import zenith

POLL_S = 60
QUICK_S, BACKOFF_S, BACKOFF_MAX_S = 600, 600, 3600  # a quick stop, and the waits after quick stops in a row
SHARE = re.compile(r"份额为 (\d+) 卡")  # the low-priority share in a queue reason, as in "当前份额为 2 卡"
READ_FAILURES = 10  # polls in a row whose platform calls fail before giving up
# The end states a job of ours can report (job list `status`), with what they mean. Observed on this account
# (status / raw_state): SUCCEEDED / Completed, FAILED / Failed on our jobs that exited non-zero, and STOPPED / Stopped,
# with no message, on our low-priority job the platform stopped on 22 December 2026 while we held more cards than the
# zone's share. An end outside this table is left for a person to look at, never retried.
ENDS = {"SUCCEEDED": "done", "FAILED": "failed", "STOPPED": "stopped"}


def job_name(run: str, member: str) -> str:
    return f"{zenith.PREFIX}{run}-{member}"


def command(run: str, member: str) -> list[str]:
    return ["bash", "scripts/zenith/engine.sh", run, "python", "-m", "evotaste.worker", "run", run, "--member", member]


def stand_in(run: str, member: str) -> list[str]:
    return ["bash", "scripts/zenith/standin.sh", run, member]


def shards(n: int, evaluation: list[str]):
    """The members of an evaluation in `n` shards and their job command."""
    def job_command(run: str, member: str) -> list[str]:
        return ["bash", "scripts/zenith/engine.sh", run, "python", "-m", "evotaste.evaluate", "run", run, *evaluation,
                "--shard", f"{member.removeprefix('shard')}/{n}"]
    return [f"shard{i}" for i in range(n)], job_command


def ran(job: dict) -> float:
    """Seconds an ended job of the platform's list existed (its times are in milliseconds)."""
    return (job["ended_at"] - job["created_at"]) / 1000


def verdict(subs: list[dict], jobs: dict[str, dict], max_failures: int) -> tuple[str, str]:
    """What a member needs, from its submissions in order: ("wait", why) while its last job is pending or running,
    ("backoff", why) while its next job waits after quick stops, ("submit", why) when it needs a job, or a final
    ("done" | "left", why)."""
    if not subs:
        return "submit", "no job yet"
    last = subs[-1]
    if "job" not in last:
        return "wait", "submission sent, receipt pending"
    if last.get("created", "SUCCEEDED") != "SUCCEEDED":
        return "left", f"the platform could not create job {last['job']} ({last['created']}): look at it"
    job = jobs.get(last["job"])
    if job is None or job.get("ended_at") is None:
        return "wait", f"job {last['job']} " + (job["status"].lower() if job else "waiting for a card")
    end = ENDS.get(job["status"])
    why = f"job {job['id']} ended {job['status']} ({job.get('raw_state')}: {job.get('state_message')})"
    if end == "done":
        return "done", why
    if end == "stopped":
        if last.get("cancelled"):
            return "left", why + ", cancelled by us"
        quick = 0
        for s in reversed(subs):  # quick stops by the platform in a row
            j = jobs.get(s.get("job"))
            if j is None or j.get("status") != "STOPPED" or s.get("cancelled") or ran(j) >= QUICK_S:
                break
            quick += 1
        until = job["ended_at"] / 1000 + min(BACKOFF_S * 2 ** (quick - 1), BACKOFF_MAX_S) if quick else 0
        if time.time() < until:
            return "backoff", (f"{why}, by the platform after {ran(job):.0f} s, quick stop {quick} in a row: next job "
                               f"at {time.strftime('%H:%M:%S UTC', time.gmtime(until))}")
        return "submit", why + ", by the platform"
    if end == "failed":
        failures = 0
        for s in reversed(subs):  # failures in a row, back to the last job that did not fail
            j = jobs.get(s.get("job"))
            if j is None or j.get("status") != "FAILED":
                break
            failures += 1
        if failures >= max_failures:
            return "left", f"{why}: {failures} failures in a row, our fault; see <home>/jobs/ and the job's log"
        return "submit", f"{why}, failure {failures} of {max_failures}"
    return "left", f"{why}: an end state this tool does not know; look at it, then record its meaning in ENDS"


def supervise(run: str, members: list[str], revision: str, max_jobs: int, max_failures: int, envs: dict[str, str],
              job_command=command) -> int:
    names = {job_name(run, m): m for m in members}
    final, failed_reads, share, reasons, backoffs = {}, 0, None, {}, {}
    while True:
        try:
            zenith.settle()
            jobs = zenith.our_jobs()
            held = [n for n in zenith.active(jobs) if n in names]
            subs = {n: [] for n in names}
            for s in zenith.submissions().values():
                if s["name"] in subs:
                    subs[s["name"]].append(s)
            for name, member in names.items():  # the queue's reasons for those still waiting to be created
                last = subs[name][-1] if subs[name] else {}
                if "job" in last and "created" not in last:
                    reason = zenith.operation(last["job"]).get("queue_reason")
                    if reason and reason != reasons.get(member):
                        reasons[member] = reason
                        say(f"{member}: queue: {reason}")
                        if (m := SHARE.search(reason)) and int(m[1]) != share:
                            share = int(m[1])
                            say(f"the queue reports a share of {share} cards")
            for name, member in names.items():
                if member in final:
                    continue
                need, why = verdict(subs[name], jobs, max_failures)
                if need in ("done", "left"):
                    final[member] = (need, why)
                    say(f"{member}: {need}: {why}")
                elif need == "backoff":
                    held.append(name)  # it keeps its place: the next member in order does not start meanwhile
                    if backoffs.get(member) != why:
                        backoffs[member] = why
                        say(f"{member}: waits: {why}")
                elif need == "submit" and len(held) < max_jobs:
                    job = zenith.submit_job(name, 1, revision, job_command(run, member), envs)
                    held.append(name)
                    say(f"{member}: submitted job {job} of revision {revision[:12]} ({why})")
            failed_reads = 0
        except zenith.PlatformError as e:
            failed_reads += 1
            say(f"platform call failed ({failed_reads} of {READ_FAILURES}): {e}")
            if failed_reads >= READ_FAILURES:
                say("giving up; start again to continue where this stopped")
                return 1
        if len(final) == len(names):
            left = {m: why for m, (need, why) in final.items() if need != "done"}
            say(f"{len(names) - len(left)} of {len(names)} members done" + "".join(
                f"\n  {m}: {why}" for m, why in left.items()))
            return 1 if left else 0
        time.sleep(POLL_S)


def say(text: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S UTC ", time.gmtime()) + text, flush=True)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    cut = argv.index("--") if "--" in argv else len(argv)  # the evaluation's arguments follow the first --
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    units = ap.add_mutually_exclusive_group(required=True)
    units.add_argument("--members", help="comma-separated member ids")
    units.add_argument("--shards", type=int, help="shards of the evaluation whose arguments follow --")
    ap.add_argument("--revision", required=True, help="the deployed revision of members without a job yet")
    ap.add_argument("--max-jobs", type=int, required=True, help="jobs of ours that may hold or wait for a card at once")
    ap.add_argument("--max-failures", type=int, default=3, help="failures in a row of one member before it is left")
    ap.add_argument("--env", action="append", default=[], type=zenith.env_setting, help="NAME=VALUE set in each job")
    ap.add_argument("--stand-in", action="store_true", help="run scripts/zenith/standin.sh instead of the worker")
    args, evaluation = ap.parse_args(argv[:cut]), argv[cut + 1:]
    if args.shards is not None:
        if args.shards < 1 or not evaluation or args.stand_in or any(a.startswith("--shard") for a in evaluation):
            ap.error("--shards needs a positive count and the evaluation's arguments after --, without --shard (each "
                     "job gets its own) and without --stand-in")
        members, job_command = shards(args.shards, evaluation)
    else:
        members, job_command = [m for m in args.members.split(",") if m], stand_in if args.stand_in else command
        if not members or evaluation:
            ap.error("--members needs member ids, and no arguments after --")
    if args.max_jobs < 1 or args.max_failures < 1:
        ap.error("--max-jobs and --max-failures must be positive")
    sys.exit(supervise(args.run, members, zenith.deployed(args.revision), args.max_jobs, args.max_failures,
                       dict(args.env), job_command))


if __name__ == "__main__":
    main()
