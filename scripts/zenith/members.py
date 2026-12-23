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
- cancelled by us (zenith.py cancel), whatever else its end: left;
- failed (the worker exited non-zero, our fault): submitted again, until K failures in a row, then left with a message;
- stopped by the platform: submitted again;
- a submission the platform failed to create with an HTTP status of 500 or more (no job exists, the platform's
  fault): submitted again, as a stop by the platform after zero seconds;
- any other end, or a submission the platform could not create with any other status or none recorded: left with a
  message for a person to look at.

A member whose submission the platform's pre-check refuses is left with the refusal until the supervisor is started
again, and the others carry on.

A stop by the platform after less than QUICK_S of running is a quick stop. After the k-th quick stop in a row, the
next job waits min(BACKOFF_S * 2**(k-1), BACKOFF_MAX_S) from that stop's end (a failed creation's end is its
operation's), logged once when the wait starts; a job that ran QUICK_S or more, whatever its end, resets the count.
The count and the times come from the platform's job list and the ledger, so a restarted supervisor keeps the same
wait.

Members are placed in the order given, and a new job is submitted only while fewer than N of its own members have a
job that holds or waits for a card, or wait after quick stops (another supervisor's members do not count), whatever
the low-priority share: a job held beyond the share can be stopped by the platform, but only jobs that wait show that
the share has grown. Every waiting job's queue reason is logged when it changes, and so is the share a reason reports.
Every job it submits runs --revision, a deployed revision, and the ledger records each job's revision: during a run
whose environment is fixed, its supervisor is always started with that run's revision.

Everything it knows comes from the platform and the ledger of zenith.py, so it can be stopped and started again at
any time. A poll ends at its first failed call to the platform, so nothing is submitted on a failed read, and failed
calls never end the supervision: polls go on every SLOW_POLL_S seconds once READ_FAILURES in a row have failed, and
the failures are logged at the first, at that switch, every hour while they last, and when they end. It exits when no
member has anything left to wait for: 0 when all are done, else 1 with each other member's reason.
"""

from __future__ import annotations

import argparse
import re
import sys
import time

import zenith

POLL_S, SLOW_POLL_S, READ_FAILURES = 60, 300, 10  # polls, and polls once READ_FAILURES in a row have failed
QUICK_S, BACKOFF_S, BACKOFF_MAX_S = 600, 600, 3600  # a quick stop, and the waits after quick stops in a row
SHARE = re.compile(r"份额为 (\d+) 卡")  # the low-priority share in a queue reason, as in "当前份额为 2 卡"
# The end states a job of ours can report (job list `status`), with what they mean. Observed on this account
# (status / raw_state): SUCCEEDED / Completed, FAILED / Failed on our jobs that exited non-zero, and STOPPED / Stopped,
# with no message, on our low-priority job the platform stopped on 22 December 2026 while we held more cards than the
# zone's share. An end outside this table is left for a person to look at, never retried. A submission whose creation
# fails has no job and no end here: a failed creation with an HTTP status of PLATFORM_FAULT or more counts as a stop by
# the platform after zero seconds (observed 23 December 2026: two queued requests ended FAILED with 503 at 13:56:57 and
# 13:57:10 UTC while low-priority scheduling was paused, no job created); with any other status or none, it is left.
ENDS = {"SUCCEEDED": "done", "FAILED": "failed", "STOPPED": "stopped"}
PLATFORM_FAULT = 500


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


def quick_stop(s: dict, jobs: dict[str, dict]) -> float | None:
    """When, in seconds, the platform ended submission `s` after less than QUICK_S of running, or None: a job of it the
    platform stopped, or its creation the platform failed (no job, zero seconds of running)."""
    if s.get("cancelled"):
        return None
    if s.get("created", "SUCCEEDED") != "SUCCEEDED":
        return s["completed_at"] / 1000 if (s.get("http_status") or 0) >= PLATFORM_FAULT else None
    j = jobs.get(s.get("job"))
    return j["ended_at"] / 1000 if j and j.get("status") == "STOPPED" and ran(j) < QUICK_S else None


def verdict(subs: list[dict], jobs: dict[str, dict], max_failures: int) -> tuple[str, str]:
    """What a member needs, from its submissions in order: ("wait", why) while its last job holds or waits for a card,
    ("backoff", why) while its next job waits after quick stops, ("submit", why) when it needs a job, or a final
    ("done" | "left", why)."""
    if not subs:
        return "submit", "no job yet"
    last = subs[-1]
    if "job" not in last:
        return "wait", "submission sent, receipt pending"
    if last.get("created", "SUCCEEDED") != "SUCCEEDED":
        end, ran_s, status = "stopped", 0, last.get("http_status")
        why = f"the platform could not create job {last['job']} ({last['created']}, HTTP status {status})"
        if last.get("cancelled"):
            return "left", why + ", cancelled by us"
        if quick_stop(last, jobs) is None:
            return "left", why + ": look at it, then record its meaning in ENDS"
    else:
        job = jobs.get(last["job"])
        if job is None or job.get("ended_at") is None:
            return "wait", f"job {last['job']} " + (job["status"].lower() if job else "waiting for a card")
        end, ran_s = ENDS.get(job["status"]), ran(job)
        why = f"job {job['id']} ended {job['status']} ({job.get('raw_state')}: {job.get('state_message')})"
        if end == "done":
            return "done", why
        if last.get("cancelled"):
            return "left", why + ", cancelled by us"
    if end == "stopped":
        quick = 0
        for s in reversed(subs):  # quick stops by the platform in a row
            if quick_stop(s, jobs) is None:
                break
            quick += 1
        until = quick_stop(last, jobs) + min(BACKOFF_S * 2 ** (quick - 1), BACKOFF_MAX_S) if quick else 0
        if time.time() < until:
            return "backoff", (f"{why}, by the platform after {ran_s:.0f} s, quick stop {quick} in a row: next job "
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
    final, failures, share, reasons, backoffs = {}, 0, None, {}, {}
    while True:
        try:
            pending = zenith.settle(names)
            jobs = zenith.our_jobs()
            for name, op in pending.items():  # the queue's reasons for those still waiting to be created
                if (reason := op.get("queue_reason")) and reason != reasons.get(name):
                    reasons[name] = reason
                    say(f"{names[name]}: queue: {reason}")
                    if (m := SHARE.search(reason)) and int(m[1]) != share:
                        share = int(m[1])
                        say(f"the queue reports a share of {share} cards")
            subs = {n: [] for n in names}
            for s in zenith.submissions().values():
                if s["name"] in subs:
                    subs[s["name"]].append(s)
            needs = {n: verdict(subs[n], jobs, max_failures) for n, m in names.items() if m not in final}
            held = sum(need in ("wait", "backoff") for need, _ in needs.values())
            for name, (need, why) in needs.items():
                member = names[name]
                if need in ("done", "left"):
                    final[member] = (need, why)
                    say(f"{member}: {need}: {why}")
                elif need == "backoff" and backoffs.get(member) != why:
                    backoffs[member] = why
                    say(f"{member}: waits: {why}")
                elif need == "submit" and held < max_jobs:
                    try:
                        job = zenith.submit_job(name, 1, revision, job_command(run, member), envs)
                        held += 1
                        say(f"{member}: submitted job {job} of revision {revision[:12]} ({why})")
                    except zenith.Refused as e:
                        final[member] = ("left", str(e))
                        say(f"{member}: left: {e}")
            if failures:
                say(f"platform calls work again after {failures} failed polls")
            failures = 0
        except zenith.PlatformError as e:
            failures += 1
            if failures == 1 or failures >= READ_FAILURES and (failures - READ_FAILURES) % (3600 // SLOW_POLL_S) == 0:
                say(f"platform call failed (poll {failures} in a row), next poll in "
                    f"{SLOW_POLL_S if failures >= READ_FAILURES else POLL_S} s: {e}")
        if len(final) == len(names):
            left = {m: why for m, (need, why) in final.items() if need != "done"}
            say(f"{len(names) - len(left)} of {len(names)} members done" + "".join(
                f"\n  {m}: {why}" for m, why in left.items()))
            return 1 if left else 0
        time.sleep(SLOW_POLL_S if failures >= READ_FAILURES else POLL_S)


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
    ap.add_argument("--max-jobs", type=int, required=True,
                    help="members that may hold or wait for a card, or wait after quick stops, at once")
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
