"""Members as jobs (scripts/zenith/members.py) against a stand-in for the platform's job routes: a job queues for one
poll, runs for one, and ends as the member's script says."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "zenith"))
import members  # noqa: E402
import zenith  # noqa: E402

REPO = Path(__file__).parents[1]
NEW, OLD = (subprocess.run(["git", "-C", str(REPO), "rev-parse", r], capture_output=True, text=True,
                           check=True).stdout.strip() for r in ("HEAD", "HEAD~1"))


class Platform:
    def __init__(self, ends: dict[str, list]):
        """`ends`: per member, how its jobs end in turn: a status after one poll of running, or (status, polls), or an
        HTTP status (an int) with which the platform fails the creation, so that no job exists."""
        self.ends = {m: list(e) for m, e in ends.items()}
        self.receipts, self.ops, self.jobs = {}, {}, {}
        self.foreign = {"id": "f" * 25, "name": "another-project", "status": "RUNNING", "ended_at": None}
        self.peak = 0
        self.touched = []  # mutating calls
        self.reason, self.queue_polls = None, 1  # a waiting submission's queue reason, and polls it waits
        self.now, self.sent = 1_800_000_000.0, []  # the clock (seconds), and when each job was submitted

    def api(self, method, path, body=None, key=None):
        if method == "POST":
            self.touched.append(path)
        if path.endswith("/jobs/precheck"):
            return {"decision": "allowed"}
        if method == "POST" and path.endswith("/jobs"):
            if key not in self.receipts:  # a replay with the same key gets the same receipt
                job = f"{len(self.receipts):025d}"
                self.receipts[key] = job
                self.sent.append(self.now)
                self.ops[job] = {"state": "RUNNING", "name": body["name"], "polls": 0}
            return {"operation_id": self.receipts[key]}
        if path.startswith("/pt/api/operations/"):
            op = self.ops[path.rsplit("/", 1)[1]]
            reason = self.reason if op["state"] == "RUNNING" else None
            return {"operation": {"state": op["state"], "queue_reason": reason,
                                  **{k: op[k] for k in ("http_status", "completed_at") if k in op}}}
        if path.startswith("/pt/api/ai/jobs?"):
            return {"jobs": [*self.jobs.values(), self.foreign]}
        raise AssertionError(f"unexpected call {method} {path}")

    def tick(self, seconds):
        self.now += seconds
        assert self.now < 1_800_000_000 + 30 * 86400, "the supervisor never finished"
        for job, op in self.ops.items():
            ends = self.ends[op["name"].rsplit("-", 1)[1]]
            if op["state"] == "RUNNING":
                op["polls"] += 1
                if op["polls"] >= self.queue_polls and isinstance(ends[0], int):  # settled after queue_polls polls
                    op.update(state="FAILED", http_status=ends.pop(0), completed_at=self.now * 1000)
                elif op["polls"] >= self.queue_polls:
                    op["state"] = "SUCCEEDED"
                    self.jobs[job] = {"id": job, "name": op["name"], "status": "RUNNING", "ended_at": None,
                                      "created_at": self.now * 1000}
            elif op["state"] == "SUCCEEDED" and (j := self.jobs[job])["ended_at"] is None:
                status, polls = ends[0] if isinstance(ends[0], tuple) else (ends[0], 1)
                if self.now - j["created_at"] / 1000 >= polls * seconds:
                    ends.pop(0)
                    j.update(status=status, raw_state="x", ended_at=self.now * 1000)
        self.peak = max(self.peak, sum(j["ended_at"] is None for j in self.jobs.values())
                        + sum(op["state"] == "RUNNING" for op in self.ops.values()))


@pytest.fixture
def platform(tmp_path, monkeypatch):
    def start(ends):
        p = Platform(ends)
        monkeypatch.setattr(zenith, "LEDGER", tmp_path / "ledger.jsonl")
        monkeypatch.setattr(zenith, "api", p.api)
        monkeypatch.setattr(members.time, "sleep", p.tick)
        monkeypatch.setattr(members.time, "time", lambda: p.now)
        for rev in (OLD, NEW):
            zenith.record({"event": "deploy", "revision": rev})
        return p
    return start


def test_members_are_resubmitted_after_a_stop_and_left_after_our_failures_or_an_unknown_end(platform, capsys):
    p = platform({"m00": ["STOPPED", "SUCCEEDED"], "m01": ["FAILED", "FAILED"], "m02": ["PREEMPTED"],
                  "m03": ["SUCCEEDED"]})
    assert members.supervise("r", ["m00", "m01", "m02", "m03"], NEW, 2, 2, {}) == 1
    sent = [json.loads(line)["name"] for line in zenith.LEDGER.read_text().splitlines()
            if json.loads(line)["event"] == "submit"]
    assert sorted(sent) == ["evotaste-r-m00"] * 2 + ["evotaste-r-m01"] * 2 + ["evotaste-r-m02", "evotaste-r-m03"]
    assert p.peak <= 2  # never more than --max-jobs of ours at once; the other project's job is not counted
    assert not [path for path in p.touched if "cancel" in path or p.foreign["id"] in path]
    out = capsys.readouterr().out
    assert "2 of 4 members done" in out
    assert "m01: job" in out and "2 failures in a row, our fault" in out
    assert "m02: job" in out and "an end state this tool does not know" in out


def test_quick_stops_in_a_row_wait_10_then_20_minutes_and_a_long_run_resets_the_count(platform, capsys):
    p = platform({"m00": ["STOPPED", "STOPPED", ("STOPPED", 11), "STOPPED", "SUCCEEDED"]})
    assert members.supervise("r", ["m00"], NEW, 1, 1, {}) == 0
    ended = sorted(j["ended_at"] / 1000 for j in p.jobs.values())
    assert [s - e for e, s in zip(ended, p.sent[1:])] == [600, 1200, 0, 600]  # the third ran 11 minutes
    assert capsys.readouterr().out.count("m00: waits: ") == 3  # once per wait


def test_a_member_waiting_after_a_quick_stop_keeps_its_place_under_max_jobs(platform):
    platform({"m00": ["STOPPED", "SUCCEEDED"], "m01": ["SUCCEEDED"]})
    assert members.supervise("r", ["m00", "m01"], NEW, 1, 1, {}) == 0
    sent = [json.loads(line)["name"] for line in zenith.LEDGER.read_text().splitlines()
            if json.loads(line)["event"] == "submit"]
    assert sent == ["evotaste-r-m00", "evotaste-r-m00", "evotaste-r-m01"]  # m01 starts only after m00 is done


def test_a_restarted_supervisor_keeps_the_wait_after_a_quick_stop(platform, capsys):
    p = platform({"m00": ["STOPPED", "SUCCEEDED"]})
    zenith.submit_job("evotaste-r-m00", 1, NEW, ["true"])  # an earlier supervisor's job, stopped after a minute
    for _ in range(2 + 5):
        p.tick(60)
    assert members.supervise("r", ["m00"], NEW, 1, 1, {}) == 0
    stop = next(j["ended_at"] / 1000 for j in p.jobs.values() if j["status"] == "STOPPED")
    assert p.sent[1] - stop == 600
    assert "quick stop 1 in a row: next job at" in capsys.readouterr().out


def test_creations_the_platform_fails_with_5xx_count_as_quick_stops_and_any_other_status_is_left(platform, capsys):
    p = platform({"m00": [503, 503, "STOPPED", "SUCCEEDED"], "m01": [400]})
    assert members.supervise("r", ["m00", "m01"], NEW, 2, 1, {}) == 1
    ends = sorted([op["completed_at"] / 1000 for op in p.ops.values() if op["name"].endswith("m00") and "http_status"
                   in op] + [j["ended_at"] / 1000 for j in p.jobs.values() if j["status"] == "STOPPED"])
    sent = [t for t, op in zip(p.sent, p.ops.values()) if op["name"].endswith("m00")]
    assert [s - e for e, s in zip(ends, sent[1:])] == [600, 1200, 2400]  # one count of quick stops in a row
    out = capsys.readouterr().out
    assert "m01: left: the platform could not create job" in out and "(FAILED, HTTP status 400): look at it" in out
    assert "1 of 2 members done" in out


def test_a_failed_creation_recorded_without_a_status_is_left_until_a_later_record_gives_one(platform):
    p = platform({"m00": ["SUCCEEDED"]})
    job = zenith.submit_job("evotaste-r-m00", 1, NEW, ["true"])
    p.ops[job]["state"] = "FAILED"
    zenith.record({"event": "created", "job": job, "state": "FAILED"})  # as the ledger had it before statuses
    assert members.verdict(list(zenith.submissions().values()), p.jobs, 1)[0] == "left"
    failed = p.now
    zenith.record(zenith.creation(job, {"state": "FAILED", "http_status": 503, "completed_at": failed * 1000}))
    assert members.supervise("r", ["m00"], NEW, 1, 1, {}) == 0
    assert p.sent[1] - failed == 600


def test_a_submission_whose_answer_was_lost_is_sent_again_and_never_becomes_a_second_job(platform):
    p = platform({"m00": ["SUCCEEDED"]})
    zenith.record({"event": "submit", "key": "evotaste-r-m00-1", "name": "evotaste-r-m00", "revision": NEW,
                   "offering": zenith.OFFERINGS[1], "body": zenith.body("evotaste-r-m00", NEW, ["true"])})
    p.api("POST", "/pt/api/compute-offerings/x/jobs", {"name": "evotaste-r-m00"}, key="evotaste-r-m00-1")
    assert members.supervise("r", ["m00"], NEW, 1, 1, {}) == 0
    assert list(p.receipts) == ["evotaste-r-m00-1"]


@pytest.mark.parametrize("end", ("STOPPED", "FAILED"))
def test_a_job_we_cancelled_is_never_submitted_again_even_if_the_cancel_s_answer_was_lost(platform, monkeypatch, end):
    p = platform({"m00": [("SUCCEEDED", 30)]})
    job = zenith.submit_job("evotaste-r-m00", 1, NEW, ["true"])
    p.tick(60)

    def api(method, path, body=None, key=None):
        if path.endswith(f"/by-id/{job}"):
            return {"job": {"name": "evotaste-r-m00"}}
        if path.endswith(f"/by-id/{job}/cancel"):  # the platform ends the job, and its answer is lost
            p.jobs[job].update(status=end, raw_state="x", ended_at=p.now * 1000)
            raise zenith.PlatformError("answer lost")
        return p.api(method, path, body, key)
    monkeypatch.setattr(zenith, "api", api)
    with pytest.raises(zenith.PlatformError):
        zenith.cancel(job)
    assert members.supervise("r", ["m00"], NEW, 1, 3, {}) == 1
    assert len(zenith.submissions()) == 1


def test_a_supervisor_sends_again_only_its_own_members_submissions(platform, monkeypatch):
    p = platform({"m00": ["SUCCEEDED"]})
    zenith.record({"event": "submit", "key": "evotaste-gate-shard0-1", "name": "evotaste-gate-shard0", "revision": NEW,
                   "offering": zenith.OFFERINGS[1], "body": zenith.body("evotaste-gate-shard0", NEW, ["true"])})

    def api(method, path, body=None, key=None):  # another supervisor's, which the platform might keep refusing
        assert key != "evotaste-gate-shard0-1", "sent another supervisor's submission"
        return p.api(method, path, body, key)
    monkeypatch.setattr(zenith, "api", api)
    assert members.supervise("r", ["m00"], NEW, 1, 1, {}) == 0


def test_a_member_the_pre_check_refuses_is_left_and_the_others_carry_on(platform, monkeypatch, capsys):
    p = platform({"m00": ["SUCCEEDED"], "m01": ["SUCCEEDED"]})
    monkeypatch.setattr(zenith, "api", lambda method, path, body=None, key=None: {"decision": "denied"} if (
        path.endswith("/precheck") and body["name"] == "evotaste-r-m00") else p.api(method, path, body, key))
    assert members.supervise("r", ["m00", "m01"], NEW, 1, 1, {}) == 1
    assert [s["name"] for s in zenith.submissions().values()] == ["evotaste-r-m01"]
    assert 'm00: left: pre-check refused evotaste-r-m00: {"decision": "denied"}' in capsys.readouterr().out


def test_failed_reads_submit_nothing_slow_the_polls_down_and_never_end_the_supervision(platform, monkeypatch, capsys):
    p = platform({"m00": ["SUCCEEDED"]})
    start, failing = p.now, iter(range(25))

    def api(method, path, body=None, key=None):  # the first 25 reads of the job list fail
        if path.startswith("/pt/api/ai/jobs?") and next(failing, None) is not None:
            raise zenith.PlatformError("maintenance")
        return p.api(method, path, body, key)
    monkeypatch.setattr(zenith, "api", api)
    assert members.supervise("r", ["m00"], NEW, 1, 1, {}) == 0
    assert p.sent == [start + 9 * 60 + 16 * 300]  # a minute apart, then five minutes from the tenth failure on
    out = [line.split(" UTC ", 1)[1] for line in capsys.readouterr().out.splitlines()]
    assert [line for line in out if line.startswith("platform call")] == [  # the first, the switch, an hour on, the end
        "platform call failed (poll 1 in a row), next poll in 60 s: maintenance",
        "platform call failed (poll 10 in a row), next poll in 300 s: maintenance",
        "platform call failed (poll 22 in a row), next poll in 300 s: maintenance",
        "platform calls work again after 25 failed polls"]


def test_every_job_runs_the_revision_the_supervisor_is_given_and_only_deployed_revisions_run(platform):
    platform({"m00": ["STOPPED", "FAILED", "SUCCEEDED"], "m01": ["SUCCEEDED"]})
    zenith.submit_job("evotaste-r-m00", 1, OLD, ["true"])  # m00's first job ran the older revision
    assert members.supervise("r", ["m00", "m01"], NEW, 2, 3, {}) == 0
    subs = [s for s in zenith.submissions().values()]
    assert [(s["name"], s["revision"]) for s in subs if s["revision"] == OLD] == [("evotaste-r-m00", OLD)]  # only that
    assert sorted(s["name"] for s in subs if s["revision"] == NEW) == ["evotaste-r-m00"] * 2 + ["evotaste-r-m01"]
    assert len(subs) == 4
    # a one-card job's card is pinned
    assert all(s["body"]["entrypoint"].startswith(f"env CUDA_VISIBLE_DEVICES=0 bash {zenith.HOME}/code/{s['revision']}/")
               for s in subs)
    with pytest.raises(SystemExit, match="not deployed"):
        zenith.submit_job("evotaste-r-m02", 1, "HEAD~2", ["true"])


def test_a_revision_a_job_needs_is_not_removed_and_a_removed_one_is_not_deployed(platform, monkeypatch):
    platform({"m00": ["STOPPED"]})
    removals, run = [], subprocess.run  # git still answers; the platform's machine is a stand-in
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: removals.append(cmd) or
                        subprocess.CompletedProcess(cmd, 0) if cmd[0] == "compute" else run(cmd, **kw))
    zenith.submit_job("evotaste-r-m00", 1, NEW, ["true"])  # waiting for a card: NEW is needed
    with pytest.raises(SystemExit, match="needed by evotaste-r-m00"):
        zenith.remove(NEW)
    zenith.remove(OLD)
    assert [cmd[-1] for cmd in removals] == [f"rm -r -- {zenith.HOME}/code/{OLD}"]
    assert zenith.live() == [NEW]
    with pytest.raises(SystemExit, match="not deployed"):
        zenith.submit_job("evotaste-r-m01", 1, OLD, ["true"])


def test_a_job_that_is_not_ours_is_never_cancelled(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(zenith, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(zenith, "api", lambda method, path, body=None, key=None:
                        calls.append((method, path)) or {"job": {"name": "another-project"}})
    with pytest.raises(SystemExit, match="not one of ours"):
        zenith.cancel("f" * 25)
    assert [m for m, _ in calls] == ["GET"]


def test_a_queued_submission_of_ours_is_cancelled_by_its_ledger_name(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(zenith, "LEDGER", tmp_path / "ledger.jsonl")
    zenith.record({"event": "submit", "key": "k", "name": "evotaste-r-m00", "revision": NEW, "offering": "o", "body": {}})
    zenith.record({"event": "receipt", "key": "k", "job": "q" * 25})
    monkeypatch.setattr(zenith, "api", lambda method, path, body=None, key=None:  # the queue lists no such job yet
                        calls.append((method, path)) or {"state": "accepted"})
    zenith.cancel("q" * 25)
    assert calls == [("POST", f"/pt/api/ai/jobs/by-id/{'q' * 25}/cancel")]
    assert zenith.submissions()["k"]["cancelled"] is True


def test_an_evaluation_runs_as_shards_kept_alive_like_members(platform):
    platform({"shard0": ["STOPPED", "SUCCEEDED"], "shard1": ["FAILED", "SUCCEEDED"]})
    with pytest.raises(SystemExit) as end:
        members.main(["gate", "--shards", "2", "--revision", NEW, "--max-jobs", "2", "--",
                      "--adapters", "base", "--episodes", "8"])
    assert end.value.code == 0
    sent = sorted((s["name"], s["revision"], s["body"]["entrypoint"].split("/job.sh ")[1])
                  for s in zenith.submissions().values())
    assert sent == [(f"evotaste-gate-shard{i}", NEW, "bash scripts/zenith/engine.sh gate python -m evotaste.evaluate "
                     f"run gate --adapters base --episodes 8 --shard {i}/2") for i in (0, 1) for _ in range(2)]


@pytest.mark.parametrize("argv", (["gate", "--shards", "2", "--revision", "r", "--max-jobs", "1"],
                                  ["gate", "--shards", "2", "--revision", "r", "--max-jobs", "1", "--", "--episodes",
                                   "8", "--shard", "0/2"],
                                  ["gate", "--members", "m00", "--revision", "r", "--max-jobs", "1", "--", "x"],
                                  ["gate", "--members", "m00", "--shards", "2", "--revision", "r", "--max-jobs", "1"]))
def test_a_shard_without_the_evaluation_or_with_its_own_shard_and_mixed_units_are_refused(argv):
    with pytest.raises(SystemExit) as end:
        members.main(argv)
    assert end.value.code == 2


def test_max_jobs_counts_only_the_supervisor_s_own_jobs(platform):
    p = platform({"m00": ["SUCCEEDED"], "m01": ["SUCCEEDED"]})
    p.jobs["o" * 25] = {"id": "o" * 25, "name": "evotaste-other-shard0", "status": "RUNNING", "ended_at": None}
    assert members.supervise("r", ["m00", "m01"], NEW, 2, 1, {}) == 0
    assert p.peak == 3  # its two beside another run's job of ours, which it never touches
    assert not [path for path in p.touched if "o" * 25 in path]


@pytest.mark.parametrize("reason", (None, "低优任务在本资源区的当前份额为 1 卡，等待空闲资源"))
def test_max_jobs_alone_caps_the_jobs_and_the_queue_s_reasons_and_share_are_logged(platform, capsys, reason):
    p = platform({"m00": ["SUCCEEDED"], "m01": ["SUCCEEDED"], "m02": ["SUCCEEDED"]})
    p.reason, p.queue_polls = reason, 2
    assert members.supervise("r", ["m00", "m01", "m02"], NEW, 2, 1, {}) == 0
    assert p.peak == 2  # --max-jobs 2, whatever the share of 1 card
    out = capsys.readouterr().out
    assert (f"m00: queue: {reason}" in out) == ("the queue reports a share of 1 cards" in out) == (reason is not None)


class Crash(BaseException):
    """The supervisor's process dies."""


@pytest.mark.parametrize("seed", range(8))
def test_random_ends_and_crashes_keep_one_job_per_member_the_cap_and_the_order(platform, monkeypatch, seed):
    """Random ends, quick and long stops, and crashes before or after a submission reaches the platform."""
    rng, names, max_jobs, placed = random.Random(seed), [f"evotaste-r-m0{i}" for i in range(4)], 2, []
    p = platform({n[-3:]: [rng.choice(["SUCCEEDED", "FAILED", "STOPPED", ("STOPPED", 12), ("FAILED", 12), 503])
                           for _ in range(6)] + ["SUCCEEDED"] for n in names})
    p.queue_polls = rng.choice([1, 2])

    def check():
        subs = {n: [s for s in zenith.submissions().values() if s["name"] == n] for n in names}
        for n in names:
            assert sum(j["name"] == n and j["ended_at"] is None for j in p.jobs.values()) + sum(
                op["name"] == n and op["state"] == "RUNNING" for op in p.ops.values()) <= 1, f"{n} has two jobs"
        assert sum(members.verdict(subs[n], p.jobs, 3)[0] in ("wait", "backoff") for n in names) <= max_jobs
        placed.extend(n for n in names if subs[n] and n not in placed)
        assert placed == sorted(placed), "members placed out of order"

    def api(method, path, body=None, key=None):
        if method == "POST" and path.endswith("/jobs") and rng.random() < 0.3:
            if rng.random() < 0.5:
                p.api(method, path, body, key)  # the platform took it, and the answer is lost with the process
            raise Crash()
        return p.api(method, path, body, key)
    monkeypatch.setattr(zenith, "api", api)
    monkeypatch.setattr(members.time, "sleep", lambda seconds: (p.tick(seconds), check()))
    for _ in range(200):
        try:
            members.supervise("r", [n[-3:] for n in names], NEW, max_jobs, 3, {})
            break
        except Crash:
            check()
    else:
        raise AssertionError("never finished")
