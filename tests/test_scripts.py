"""The operating scripts, each the real script in a scratch repository root with stand-ins for what it starts (the
worker, the evaluation, the run report, the harvest), cards whose free memory is a file each, and no waiting: the
supervisor's handling of finished, failed and stalled lists, of cards without room and of regrouping; the unattended
hand-over to more cards; the scheduled restarts; and the unattended chain after a run's last step."""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
CARDS = (90, 91, 92)  # no card of the machine, so that what our real workers hold there never counts as busy here

WORKER = '''"""A stand-in for `python -m evotaste.worker run <run> --members <list> [arguments]`: what it does is
written in behaviour/<list>: `die` (exit at once), `commit` (a step of every member, then exit 1) or `run` (a step of
every member every 0.3 s until it is stopped)."""
import json, os, sys, time
run, members = sys.argv[2], sys.argv[4]
with open("starts", "a") as f:
    f.write(members + "\\n")
with open("cards", "a") as f:
    f.write(" ".join([members, os.environ["CUDA_VISIBLE_DEVICES"], *sys.argv[5:]]) + "\\n")


def step():
    for m in members.split(","):
        path = os.path.join(run, "members", m, "state.json")
        state = json.load(open(path)) if os.path.exists(path) else {"status": "active", "step": 0, "probes": []}
        if state["status"] in ("done", "failed"):
            continue
        state["step"] += 1
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(state, f)
        os.replace(path + ".tmp", path)


behaviour = open(os.path.join("behaviour", members)).read().strip()
if behaviour == "commit":
    step()
while behaviour == "run":
    time.sleep(0.3)
    step()
sys.exit(1)
'''

STAGE = '''"""A stand-in for a command of the chain after a run. Its arguments are a line of `calls`; behaviour/{name},
if there, makes it exit 1: `die` every time, `die-once` the first time. Otherwise it leaves what the command leaves."""
import os, sys
args = sys.argv[1:]
with open("calls", "a") as f:
    f.write(" ".join(["{name}", *args]) + "\\n")
path = os.path.join("behaviour", "{name}")
behaviour = open(path).read().strip() if os.path.exists(path) else ""
if behaviour == "die-once":
    os.remove(path)
if behaviour:
    sys.exit(1)
'''
LEAVES = {
    "evaluate": '''with open("eval-cards", "a") as f:
    f.write(os.environ["CUDA_VISIBLE_DEVICES"] + "\\n")
out = os.path.join(args[1], "eval", args[args.index("--tag") + 1])
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "summary.json"), "w").write("{}")
''',
    "method/run_report": 'print("the run report of", args[0])\n',
    "harvest": '''os.makedirs("docs/harvest", exist_ok=True)
open(os.path.join("docs/harvest", os.path.basename(args[1]) + ".yaml"), "w").write("run: r\\n")
''',
}

NVIDIA_SMI = f'''#!/bin/sh
# free memory of card <c> is the content of free/<c>, 45000 MiB without one; in the two forms the scripts ask for
free() {{ cat "free/$1" 2>/dev/null || echo 45000; }}
case "$*" in
  *index,memory.free*) for c in {" ".join(map(str, CARDS))}; do echo "$c, $(free "$c")"; done ;;
  *) while [ $# -gt 1 ]; do [ "$1" = -i ] && free "$2"; shift; done ;;
esac
'''


class Machine:
    def __init__(self, root: Path):
        self.root, self.logs, self.processes = root, root / "logs" / "r", []

    def script(self, name: str, *args: str) -> subprocess.Popen:
        """Start a real script of scripts/ in the scratch root, as its own process group."""
        env = {**os.environ, "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}"}
        with open(self.root / f"{name}.out", "a") as out:
            p = subprocess.Popen(["bash", str(SCRIPTS / name), *args], cwd=self.root, env=env, stdout=out,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        self.processes.append(p)
        return p

    def supervise(self, lists: str, behaviours: dict) -> None:
        (self.logs / "lists").write_text(lists)
        for members, what in behaviours.items():
            (self.root / "behaviour" / members).write_text(what)
        self.script("supervise_run.sh", "runs/r")

    def free(self, card: int, mib: int) -> None:
        (self.root / "free" / str(card)).write_text(f"{mib}\n")

    def lines(self, name: str) -> list[str]:
        path = self.root / name
        return path.read_text().splitlines() if path.exists() else []

    def state(self, member: str, **state) -> dict:
        """Read a member's state, or write one first."""
        path = self.root / "runs" / "r" / "members" / member / "state.json"
        if state:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"probes": [], **state}))
        return json.loads(path.read_text())

    @staticmethod
    def wait(condition, seconds=60) -> None:
        deadline = time.time() + seconds
        while time.time() < deadline and not condition():
            time.sleep(0.1)
        assert condition()


@pytest.fixture
def machine(tmp_path):
    """A repository root with the stand-ins, three cards with room and no waiting."""
    m = Machine(tmp_path)
    stages = [(f"evotaste/{module}.py", STAGE.format(name=module.split("/")[-1].replace("run_", "")) + leaves)
              for module, leaves in LEAVES.items()]
    for path, text in (("evotaste/__init__.py", ""), ("evotaste/method/__init__.py", ""),
                       ("evotaste/worker.py", WORKER), *stages, ("bin/nvidia-smi", NVIDIA_SMI),
                       ("bin/sleep", "#!/bin/sh\nexec /bin/sleep 0.05\n")):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
        (tmp_path / path).chmod(0o755)
    for directory in ("logs/r", "runs/r", "behaviour", "free"):
        (tmp_path / directory).mkdir(parents=True)
    (m.logs / "gpus").write_text(" ".join(map(str, CARDS)) + "\n")
    yield m
    for p in m.processes:
        try:  # the script and what it started in its group
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        p.wait(10)
    for pid in subprocess.run(["pgrep", "-f", "^python -m evotaste.worker run runs/r --members "], capture_output=True,
                              text=True).stdout.split():
        try:  # stand-in workers left: only those started in this test's directory, each by its PID
            if os.readlink(f"/proc/{pid}/cwd") == os.path.realpath(tmp_path):
                os.kill(int(pid), signal.SIGTERM)
        except OSError:
            pass


# The supervisor

def test_the_supervisor_leaves_a_list_alone_after_three_restarts_without_progress(machine):
    machine.supervise("a,b\nc\n", {"a,b": "die", "c": "commit"})
    machine.wait(lambda: (machine.logs / "stalled").exists())
    time.sleep(1.5)  # several more passes
    starts = machine.lines("starts")
    assert starts.count("a,b") == 4  # started, and restarted three times without anything committed
    assert starts.count("c") > 4  # a list that commits something each time is restarted as long as it dies
    assert (machine.logs / "stalled").read_text() == "a,b\n"
    log = (machine.logs / "supervisor.log").read_text()
    assert log.count("NOT started again: a,b was restarted 3 times in a row without a newly committed step") == 1


def test_a_list_that_finds_no_card_with_room_waits_and_is_not_stalled(machine):
    for card in CARDS:
        machine.free(card, 39000)  # a worker is started where 40000 MiB are free, unless need-free-mib says otherwise
    machine.supervise("a\n", {"a": "commit"})
    time.sleep(2)  # many passes
    assert machine.lines("starts") == [] and not (machine.logs / "stalled").exists()
    machine.free(91, 43000)
    (machine.logs / "need-free-mib").write_text("42000\n")
    machine.wait(lambda: machine.lines("cards")[:1] == ["a 91"])  # and it is started where it fits, nowhere else
    machine.wait(lambda: len(machine.lines("cards")) >= 3)
    assert set(machine.lines("cards")) == {"a 91"}


def test_the_supervisor_never_starts_a_list_whose_members_are_all_done_or_failed(machine):
    machine.state("d", status="done", step=4)
    machine.state("f", status="failed", step=2)
    machine.supervise("d,f\nd,new\nc\n", {"d,f": "run", "d,new": "commit", "c": "commit"})
    machine.wait(lambda: machine.lines("starts").count("c") >= 3)
    starts = machine.lines("starts")
    assert "d,f" not in starts and "d,new" in starts  # a member that has not started is not finished


def test_the_supervisor_hands_regrouped_members_over_at_a_checkpoint(machine):
    logs = machine.logs
    machine.supervise("x,y,z\n", {"x,y,z": "run", "x,y": "run", "z": "run"})
    machine.wait(lambda: machine.lines("starts") == ["x,y,z"])
    (logs / "lists").write_text("x,y\nz\n")  # one worker's members spread over two
    machine.wait(lambda: len(machine.lines("starts")) == 3)
    log = (logs / "supervisor.log").read_text()
    stop = log.index("its list is no longer in lists (x,y,z)")
    assert all(log.index(f"): {members}\n") > stop for members in ("x,y", "z"))  # only after the old worker was stopped
    assert sorted(machine.lines("starts")[1:]) == ["x,y", "z"] and not (logs / "stalled").exists()
    assert min(machine.state(m)["step"] for m in "xyz") >= 1  # after a checkpoint of all its members, not before


def test_a_failed_member_does_not_hold_up_the_hand_over_or_an_upgrade(machine):
    """A failed member's step never moves again; the checkpoint the supervisor waits for is the other members'."""
    logs = machine.logs
    machine.state("z", status="failed", step=0)
    machine.supervise("x,y,z\n", {"x,y,z": "run", "x,y": "run"})
    machine.wait(lambda: machine.lines("starts") == ["x,y,z"])
    time.sleep(1.2)  # the flag counts for workers started before it, by the second
    (logs / "upgrade-after").write_text("")  # stop it after its next checkpoint and start it again on new code
    machine.wait(lambda: machine.lines("starts") == ["x,y,z", "x,y,z"])
    assert "for upgrade: x,y,z" in (logs / "supervisor.log").read_text()
    (logs / "upgrade-after").unlink()
    (logs / "lists").write_text("x,y\nz\n")  # and the hand-over: z alone is finished, and is not started
    machine.wait(lambda: machine.lines("starts")[2:] == ["x,y"])
    assert "its list is no longer in lists (x,y,z)" in (logs / "supervisor.log").read_text()
    assert machine.state("z") == {"probes": [], "status": "failed", "step": 0} and not (logs / "stalled").exists()


# The hand-over to more cards

def prepared_regroupings(machine) -> None:
    """One worker of x, y and z on card 90, and what was prepared for two and for three cards."""
    logs = machine.logs
    (logs / "gpus").write_text("90\n")
    (logs / "need-free-mib").write_text("40000\n")
    (logs / "worker-args").write_text("--one\n")
    for n, lists in ((2, "x,y\nz\n"), (3, "x\ny\nz\n")):
        (logs / f"lists.{n}").write_text(lists)
        (logs / f"worker-args.{n}").write_text(f"--workers {n}\n")


def test_the_hand_over_waits_for_the_release_and_regroups_over_the_cards_with_room(machine):
    logs = machine.logs
    prepared_regroupings(machine)
    machine.free(91, 39000)
    machine.free(92, 39000)
    machine.supervise("x,y,z\n", {members: "run" for members in ("x,y,z", "x,y", "z", "x", "y")})
    machine.script("hand_over.sh", "runs/r", "logs/r/released", "91 92")
    machine.wait(lambda: machine.lines("starts") == ["x,y,z"])
    time.sleep(1)

    def control() -> tuple[str, str, str]:
        return tuple((logs / name).read_text() for name in ("gpus", "worker-args", "lists"))
    assert control() == ("90\n", "--one\n", "x,y,z\n")  # nothing before the release, whatever the cards' memory
    (logs / "released").write_text("")
    machine.wait(lambda: "no released card has 40000 MiB free" in (logs / "chain.log").read_text())
    time.sleep(1)
    assert control() == ("90\n", "--one\n", "x,y,z\n")  # released, but a worker fits on neither
    machine.free(91, 45000)
    machine.wait(lambda: (logs / "hand-over.done").exists())
    assert control() == ("90 91\n", "--workers 2\n", "x,y\nz\n")  # the card with room joins; 92 is left out
    chain = (logs / "chain.log").read_text()
    written = [chain.index(f"hand-over: {line}")
               for line in ("gpus: 90 91", "worker-args: --workers 2", "lists: x,y z")]
    assert written == sorted(written)  # the cards and arguments first, the lists last
    assert machine.lines("cards") == ["x,y,z 90 --one", "x,y 90 --workers 2", "z 91 --workers 2"]
    assert "2 workers on gpus 90 91" in (logs / "hand-over.done").read_text()
    assert not (logs / "hand-over.failed").exists() and not (logs / "stalled").exists()
    assert min(machine.state(m)["step"] for m in "xyz") >= 2  # each has made a step under its new worker


def test_the_hand_over_writes_nothing_when_a_regrouping_is_incomplete_or_nobody_would_act_on_it(machine):
    logs = machine.logs
    prepared_regroupings(machine)
    (logs / "lists").write_text("x,y,z\n")
    (logs / "released").write_text("")
    (logs / "lists.3").write_text("x\ny\n")  # z would never train again
    assert machine.script("hand_over.sh", "runs/r", "logs/r/released", "91 92").wait(30) == 1
    assert "lists.3 must hold exactly the members of logs/r/lists" in (logs / "hand-over.failed").read_text()
    (logs / "lists.3").write_text("x\ny\nz\n")
    assert machine.script("hand_over.sh", "runs/r", "logs/r/released", "91 92").wait(30) == 1  # no supervisor
    assert "no supervisor of runs/r is running" in (logs / "hand-over.failed").read_text()
    (logs / "stalled").write_text("x,y,z\n")
    machine.supervise("x,y,z\n", {"x,y,z": "run"})
    assert machine.script("hand_over.sh", "runs/r", "logs/r/released", "91 92").wait(30) == 1
    assert "the run has stalled (x,y,z)" in (logs / "hand-over.failed").read_text()
    assert [(logs / name).read_text() for name in ("gpus", "worker-args", "lists")] == ["90\n", "--one\n", "x,y,z\n"]
    assert not (logs / "hand-over.done").exists()


# The scheduled restarts

def test_the_roll_touches_upgrade_after_at_each_further_multiple_of_its_steps_and_ends_with_the_run(machine):
    logs, flag = machine.logs, machine.logs / "upgrade-after"
    (logs / "lists").write_text("a,b\nc\n")
    machine.state("a", status="active", step=3)
    machine.state("b", status="active", step=5)
    machine.state("c", status="failed", step=1)  # a failed member's step never moves again and holds nothing up
    roll = machine.script("roll_run.sh", "runs/r", "4")
    time.sleep(1)  # many passes
    assert not flag.exists()  # a has not committed step 4 yet
    machine.state("a", status="active", step=4)
    machine.wait(lambda: flag.exists())
    assert [line.split(" ", 2)[2] for line in machine.lines("logs/r/chain.log")] == [
        "roll: upgrade-after touched at step 4"]
    flag.unlink()  # (touched again, it would be there again)
    machine.state("a", status="active", step=7)
    machine.state("b", status="active", step=10)
    time.sleep(1)
    assert not flag.exists() and len(machine.lines("logs/r/chain.log")) == 1  # not before the next multiple, 8
    machine.state("a", status="active", step=9)
    machine.wait(lambda: flag.exists())
    assert machine.lines("logs/r/chain.log")[1].endswith("roll: upgrade-after touched at step 9")  # the next is 12
    machine.state("a", status="done", step=12)
    time.sleep(1)
    assert roll.poll() is None and len(machine.lines("logs/r/chain.log")) == 2  # b is on its course, at step 10
    machine.state("b", status="failed", step=10)
    assert roll.wait(30) == 0 and len(machine.lines("logs/r/chain.log")) == 2


# The chain after the last step

def finished_run(machine, last: str, baselines: str = "c") -> None:
    """A run of four steps with probes every two, on two cards, of a, b and c, the `baselines` of role baseline and
    the others of the default role; c is `last`."""
    members = "".join(f"- {{id: {m}, role: baseline}}\n" if m in baselines else f"- {{id: {m}}}\n" for m in "abc")
    (machine.root / "runs" / "r" / "config.yaml").write_text(f"training: {{steps: 4}}\nprobes: {{every: 2}}\n"
                                                             f"members:\n{members}")
    (machine.logs / "gpus").write_text("90 91\n")
    (machine.logs / "lists").write_text("a,b\nc\n")
    machine.state("a", status="done", step=4)
    machine.state("b", status="failed", step=1)
    machine.state("c", status=last, step=4 if last == "done" else 3)


def test_after_the_last_step_the_chain_evaluates_reports_ranks_and_stops_before_the_blind_families(machine):
    root, logs = machine.root, machine.logs
    finished_run(machine, "active")
    (root / "behaviour" / "report").write_text("die-once")
    chain = machine.script("finish_run.sh", "runs/r", "8")
    machine.wait(lambda: "waiting for every member" in "".join(machine.lines("logs/r/chain.log")))
    time.sleep(1)
    assert machine.lines("calls") == []  # nothing while a member is on its course
    machine.state("c", status="done", step=4)
    assert chain.wait(60) == 0
    calls = machine.lines("calls")
    evaluations = [f"evaluate run runs/r --adapters {adapters} --samples 8 --shard {i}/2 --tag {tag}"
                   for tag, adapters in (("final", "base,population@4"), ("early", "population@2")) for i in (0, 1)]
    assert sorted(calls[:2]) == evaluations[:2] and sorted(calls[2:4]) == evaluations[2:]  # a shard per card
    assert calls[4:] == ["report runs/r", "report runs/r",  # the first failed, and a stage is tried twice
                         "harvest rank runs/r --tag final --early-tag early"]
    assert set(machine.lines("eval-cards")) <= {"90", "91"}
    assert (root / "results" / "r" / "run-report.txt").read_text() == "the run report of runs/r\n"
    assert (root / "docs" / "harvest" / "r.yaml").exists()
    assert "not committed; the blind families are not opened" in (logs / "finish.done").read_text()
    assert not (logs / "finish.failed").exists() and not (root / ".git").exists()


def test_after_the_last_step_of_a_run_of_baselines_only_the_chain_has_no_early_harvest(machine):
    finished_run(machine, "done", baselines="abc")
    assert machine.script("finish_run.sh", "runs/r", "8").wait(60) == 0
    calls = machine.lines("calls")
    assert sorted(calls[:2]) == [f"evaluate run runs/r --adapters base,population@4 --samples 8 --shard {i}/2 --tag "
                                 "final" for i in (0, 1)]
    assert calls[2:] == ["report runs/r", "harvest rank runs/r --tag final"]  # no early evaluation, no early tag
    assert "then final (base,population@4) with 8 samples" in (machine.logs / "chain.log").read_text()
    assert (machine.logs / "finish.done").exists() and not (machine.logs / "finish.failed").exists()


def test_the_chain_stops_when_the_run_has_stalled_or_a_stage_has_failed_twice(machine):
    root, logs = machine.root, machine.logs
    finished_run(machine, "active")
    (logs / "stalled").write_text("c\n")
    assert machine.script("finish_run.sh", "runs/r", "8").wait(30) == 1
    assert "the run has stalled (c): nothing was evaluated" in (logs / "finish.failed").read_text()
    assert machine.lines("calls") == []
    (logs / "stalled").unlink()
    machine.state("c", status="done", step=4)
    (root / "behaviour" / "report").write_text("die")
    assert machine.script("finish_run.sh", "runs/r", "8").wait(60) == 1
    assert "report failed twice: stopped there" in (logs / "finish.failed").read_text()
    calls = machine.lines("calls")
    assert len(calls) == 6 and calls[4:] == ["report runs/r", "report runs/r"]  # and nothing after it
    assert not (logs / "finish.done").exists() and not (root / "docs").exists()
