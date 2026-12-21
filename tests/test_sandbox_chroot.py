"""The chroot sandbox's guarantees (EVOTASTE_SANDBOX=chroot, as root in a container without namespaces: the Zenith
machine and its jobs): a program reads nothing but its tree, writes nothing outside its /tmp, has no network or IPC,
keeps the bwrap sandbox's limits, and leaves no process behind. Without root only the refusal to run is tested."""

import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from evotaste.sandbox import host as sandbox, supervisor
from evotaste.sandbox.host import FILE_BYTES, Sandbox, run_python

REPO = Path(__file__).resolve().parents[1]
SLOT = pytest.mark.skipif(sandbox.MODE != "chroot" or os.geteuid() != 0,
                          reason="needs EVOTASTE_SANDBOX=chroot as root (a Zenith machine or job)")


def run(code, **kw):
    kw.setdefault("timeout_s", 10)
    kw.setdefault("memory_mb", 512)
    return run_python(code, **kw)


def current():
    return getattr(sandbox._local, "sandbox", None)


def stray(marker: str) -> str:
    time.sleep(0.3)
    return subprocess.run(["pgrep", "-af", marker], capture_output=True, text=True).stdout.strip()


def test_selecting_chroot_without_root_stops_the_process():
    if os.geteuid() == 0:
        pytest.skip("runs as root")
    r = subprocess.run([sys.executable, "-c", "from evotaste.sandbox import run_python\n"
                        "print(run_python('pass', timeout_s=1, memory_mb=256))"],
                       env={**os.environ, "EVOTASTE_SANDBOX": "chroot"}, capture_output=True, text=True, cwd=REPO)
    assert r.returncode != 0 and "needs a process running as root" in r.stderr and r.stdout == ""


def test_an_unknown_way_stops_the_process():
    r = subprocess.run([sys.executable, "-c", "import evotaste.sandbox"], capture_output=True, text=True, cwd=REPO,
                       env={**os.environ, "EVOTASTE_SANDBOX": "none"})
    assert r.returncode != 0 and "EVOTASTE_SANDBOX must be bwrap or chroot" in r.stderr


@SLOT
def test_sees_only_its_tree():
    r = run(f"""
import os, sys
print(sorted(os.listdir('/')), sorted(os.listdir('/tmp')), os.getuid() == os.getgid() > 0, os.getgroups())
for p in [{str(REPO)!r}, '/proc', '/sys', '/etc', '/root', '/personal_fast_storage/evo-taste/code',
          '/public_fast_storage', '/public-dataset', {str(Path(sys.prefix) / 'bin' / 'vllm')!r}]:
    print(p, os.path.exists(p))
import numpy, scipy.optimize
print(numpy.__version__, scipy.__version__)
""", files={"data.txt": "x"})
    assert r.ok, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0].endswith("['data.txt', 'main.py'] True []"), lines[0]
    assert all(line.endswith(" False") for line in lines[1:10]), r.stdout


@SLOT
def test_cannot_write_or_change_anything_outside_its_tmp(tmp_path):
    targets = ["/x", "/usr/x", "/dev/x", "/tmp/../x", str(Path(sys.prefix) / "x"), str(Path(sys.base_prefix) / "x"),
               "/public_fast_storage/x", "/personal_fast_storage/evo-taste/x", f"/{uuid.uuid4().hex}"]
    r = run(f"""
import os, sys
for p in {targets!r}:
    try:
        open(p, 'w').write('x')
        print('wrote', p)
    except OSError as e:
        print('refused', p, e.errno)
for f in [lambda: os.chmod(sys.executable, 0o777), lambda: os.mkdir('/d'), lambda: os.symlink('/tmp', '/l'),
          lambda: os.rename('/dev', '/dev2'), lambda: os.utime(os.__file__), lambda: os.chroot('/tmp'),
          lambda: os.setuid(0), lambda: os.mknod('/tmp/n', 0o666 | 0o020000, os.makedev(1, 3))]:
    try:
        f()
        print('changed')
    except OSError as e:
        print('refused', e.errno)
open('/dev/null', 'w').write('discarded')
open('/tmp/scratch', 'w').write('ok')
print(open('/tmp/scratch').read())
""")
    assert r.ok, r.stderr
    assert "wrote" not in r.stdout and "changed" not in r.stdout and r.stdout.endswith("ok\n"), r.stdout
    assert r.stdout.count("refused") == len(targets) + 8
    assert not any(Path(p).exists() for p in targets[4:])  # nothing appeared on the machine either


@SLOT
def test_links_planted_in_tmp_are_never_followed_by_the_supervisor(tmp_path):
    run("pass")
    box = current()
    target = tmp_path / "planted"
    r = run(f"""
import os
os.unlink('main.py')
for name in ('main.py', 'solution.py', 'instance.json', 'dir'):
    os.symlink({str(target)!r} + name, name)
print('planted')
""")
    assert r.stdout == "planted\n"
    r = run("import os\nprint(sorted(os.listdir('.')), open('solution.py').read())", files={"solution.py": "own"})
    assert r.ok and r.stdout == "['main.py', 'solution.py'] own\n" and current() is box
    assert list(tmp_path.iterdir()) == []


@SLOT
def test_no_network_and_no_shared_ipc():
    r = run("""
import ctypes, os, socket
for family, kind in [(socket.AF_INET, socket.SOCK_STREAM), (socket.AF_INET6, socket.SOCK_DGRAM),
                     (socket.AF_UNIX, socket.SOCK_STREAM), (socket.AF_NETLINK, socket.SOCK_RAW)]:
    try:
        socket.socket(family, kind)
        print('socket')
    except OSError as e:
        print(e.errno)
libc = ctypes.CDLL(None, use_errno=True)
def call(*args):
    n = libc.syscall(*args)
    print(ctypes.get_errno() if n < 0 else 'ok')
call(29, 0, 4096, 0o1600)  # shmget
call(64, 0, 1, 0o1600)  # semget
call(68, 0, 0o1600)  # msgget
call(240, b'/evo_leak', os.O_CREAT | os.O_RDWR, 0o600, None)  # mq_open
call(248, b'user', b'evo-leak', b'x', 1, -4)  # add_key
call(39)  # getpid
""")
    assert r.ok, r.stderr
    assert r.stdout.split() == ["1"] * 9 + ["ok"], r.stdout  # EPERM throughout, then an ordinary call
    # an x32 call: refused by the filter, or (Zenith's own container filter) the process is killed
    r = run("import ctypes\nprint(ctypes.CDLL(None, use_errno=True).syscall(0x40000000 + 41, 2, 1, 0))")
    assert r.stdout == "-1\n" or (r.returncode == 128 + signal.SIGSYS and r.stdout == ""), r


@SLOT
def test_limits_are_those_of_bwrap():
    r = run("x = bytearray(600 << 20)", memory_mb=512)
    assert r.returncode != 0 and "MemoryError" in r.stderr
    r = run("while True:\n    print('x' * 1000)")
    assert r.returncode != 0 and not r.timed_out and len(r.stdout) <= FILE_BYTES
    r = run("while True:\n    pass", timeout_s=1)
    assert r.returncode == 128 + signal.SIGXCPU and not r.timed_out and 1 <= r.cpu_s < 2
    forks = """
import os, time
n = 1
try:
    while True:
        if os.fork() == 0:
            time.sleep(30)
            os._exit(0)
        n += 1
except OSError as e:
    print(n, e.errno)
"""
    assert run(forks).stdout == "31 11\n"  # as in bwrap: 32 tasks with the supervisor's, then EAGAIN


@SLOT
def test_clocks_are_blocked_for_a_scored_program():
    from evotaste.open_tasks.harness import HARNESS
    r = run(HARNESS, files={"solution.py": "import time\ndef f(seed):\n    return time.time()\n",
                            "instance.json": '{"args": [], "hidden": null, "function": "f", "seed": 1, '
                                             '"prepare": ""}'}, timeout_s=2, memory_mb=1024)
    assert r.ok and '"ok": false' in r.stdout and "the clock is not available" in r.stdout, (r.stdout, r.stderr)


@SLOT
def test_hanging_program_is_killed_with_everything_it_started():
    marker = f"evotaste-{uuid.uuid4().hex}"
    run("pass")
    before = current()
    r = run(f"""
import os, subprocess, sys, time
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        os.execv(sys.executable, [sys.executable, '-c', 'import time; time.sleep(60)', '{marker}'])
    os._exit(0)
subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)', '{marker}'], start_new_session=True)
time.sleep(60)
""", timeout_s=0.25)
    assert r.timed_out and not r.undecided and r.returncode is None
    assert stray(marker) == "" and current() is None and not before.alive()


@SLOT
def test_a_slot_taken_over_from_a_dead_process_is_cleared_first():
    """The caller dies: its supervisor and the job's main process die with it; a detached grandchild lives on until
    the slot's next holder kills it, before its first job."""
    marker = uuid.uuid4().hex
    run("pass")  # this thread holds a slot, so the caller takes the next one
    sleep = "os.execv(sys.executable, [sys.executable, '-c', 'import time; time.sleep(60)', '{}', '" + marker + "'])\n"
    inner = "import os, sys\nif os.fork() == 0:\n    os.setsid()\n    " + sleep.format("child") + sleep.format("main")
    caller = subprocess.Popen([sys.executable, "-c", "import sys; from evotaste.sandbox import run_python; "
                               "run_python(sys.argv[1], timeout_s=60, memory_mb=256)", inner], cwd=REPO)
    deadline = time.monotonic() + 60
    while not (stray(f"sleep.60. main {marker}") and stray(f"sleep.60. child {marker}")):
        assert time.monotonic() < deadline, "the sandboxed sleepers never started"
    caller.kill()
    caller.wait()
    assert stray(f"sleep.60. main {marker}") == "" and stray(f"sleep.60. child {marker}") != ""
    box = Sandbox()  # the freed slot: its supervisor reports ready only once the grandchild is gone
    try:
        assert stray(f"sleep.60. child {marker}") == ""
    finally:
        box.close()


@SLOT
def test_a_job_can_signal_or_trace_neither_its_supervisor_nor_the_host():
    r = run(f"""
import ctypes, os, signal
libc = ctypes.CDLL(None, use_errno=True)
for pid in (1, {os.getpid()}, os.getppid()):  # the container's init, the host, the supervisor
    try:
        os.kill(pid, 0)
        print('reached', pid)
    except PermissionError:
        pass
print(libc.ptrace(16, os.getppid(), 0, 0))  # PTRACE_ATTACH
os.kill(os.getppid(), signal.SIGKILL)
""")
    assert r.returncode == 1 and r.stdout == "-1\n" and "PermissionError" in r.stderr
    assert current().alive()


@SLOT
def test_concurrent_slots_use_their_own_uids_and_trees():
    boxes = [Sandbox(), Sandbox()]
    try:
        assert boxes[0].slot.uid != boxes[1].slot.uid and boxes[0].slot.root != boxes[1].slot.root
        assert supervisor.user_processes(boxes[0].slot.uid) == []
    finally:
        for box in boxes:
            box.close()
