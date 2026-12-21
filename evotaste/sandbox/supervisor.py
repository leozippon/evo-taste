"""The supervisor of a long-lived sandbox: runs one job at a time, each in a fresh interpreter, and resets the sandbox
after it.

Started by host.py as `python -I -B supervisor.py <request fd> <response fd> <python>` inside bwrap, where it is PID 1
of the sandbox's namespaces; or, for a chroot slot (chroot.py), as `... <python> <slot root> <slot uid> <seccomp fd>`
as root outside the slot's tree. Standard library only. Messages are length-prefixed JSON. Per job: write the files
read-only into the empty /tmp, start the interpreter with the job bootstrap (hard limits on address space, CPU, file
size, task count and POSIX message queue bytes), wait for it up to its wall-clock limit, then kill every process the
job left, reap them, and empty /tmp. The answer, sent before /tmp is emptied so that a slow reset never delays a
verdict, gives the job's CPU time (all its processes, reaped) and, when the wall clock ran out, how long its main
process had been waiting for a CPU, and says whether the sandbox is still clean; a second message says whether the
reset worked. The host discards the sandbox after a timeout, a death by signal, a process left behind, a failed or
late reset, or left-over System V IPC objects.

In bwrap the job's processes are every process of the namespace but PID 1. The supervisor is not dumpable, so jobs
(same uid, no capabilities) cannot ptrace it or open its /proc entries, and it installs no signal handlers, so as the
namespace's init it ignores every signal a job can send it.

In a chroot slot the job's processes are the processes of the slot's uid. Each job's process enters the slot's tree,
drops to the slot's uid and gid with no supplementary groups, dies with the supervisor, sets no_new_privs and installs
the seccomp filter, all before its interpreter starts. The supervisor is a child subreaper, so it reaps (and counts
the CPU time of) every process a job leaves, and a job's uid can neither signal nor trace it. A job cannot reach the
supervisor's files: it writes nothing outside the slot's /tmp, and the supervisor writes there only once every
process of the uid is gone, refusing to follow links. At start it kills and clears whatever an earlier holder of the
slot left.
"""

import ctypes
import json
import os
import resource
import shutil
import signal
import struct
import subprocess
import sys
import time

# Runs first in every job: hard limits it cannot raise, then /tmp/main.py as __main__.
BOOT = """\
import resource, runpy, sys
mb, cpu, fsize, tasks = map(int, sys.argv[1:5])
for r, v in ((resource.RLIMIT_AS, mb << 20), (resource.RLIMIT_FSIZE, fsize), (resource.RLIMIT_NPROC, tasks),
             (resource.RLIMIT_CORE, 0), (resource.RLIMIT_MSGQUEUE, 0)):
    resource.setrlimit(r, (v, v))
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
sys.argv = ["main.py"]
del resource, mb, cpu, fsize, tasks, r, v
runpy.run_path("/tmp/main.py", run_name="__main__")
"""
REAP_S = 2  # time allowed for killed processes to disappear
PR_SET_PDEATHSIG, PR_SET_DUMPABLE, PR_SET_SECCOMP, PR_SET_CHILD_SUBREAPER, PR_SET_NO_NEW_PRIVS = 1, 4, 22, 36, 38
SECCOMP_MODE_FILTER = 2

TMP = "/tmp"  # the jobs' directory, as the supervisor sees it
ROOT: str | None = None  # chroot slot: its tree
UID: int | None = None  # chroot slot: its uid, also its gid
_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]


class _Filter(ctypes.Structure):  # struct sock_fprog
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


_FILTER: _Filter | None = None
_FILTER_CODE = None  # keeps the filter's instructions alive


def prctl(*args: int) -> None:
    if _LIBC.prctl(*args, *[0] * (5 - len(args))) != 0:
        raise OSError(ctypes.get_errno(), f"prctl{args}")


def send(fd: int, obj) -> None:
    data = json.dumps(obj).encode()
    data = struct.pack("<Q", len(data)) + data
    while data:
        data = data[os.write(fd, data):]


def receive(fd: int):
    """The next message, or None at end of file."""
    def exactly(n):
        chunks = []
        while n:
            chunk = os.read(fd, min(n, 1 << 20))
            if not chunk:
                return None
            chunks.append(chunk)
            n -= len(chunk)
        return b"".join(chunks)
    head = exactly(8)
    return None if head is None else json.loads(exactly(struct.unpack("<Q", head)[0]))


def user_processes(uid: int) -> list[int]:
    """Every process (zombies included) whose real uid is `uid`, from the machine's /proc."""
    pids = []
    for p in os.listdir("/proc"):
        if p.isdigit():
            try:
                with open(f"/proc/{p}/status") as f:
                    real = next(line for line in f if line.startswith("Uid:")).split()[1]
            except (OSError, StopIteration):
                continue  # gone
            if int(real) == uid:
                pids.append(int(p))
    return pids


def kill_user(uid: int) -> None:
    """SIGKILL every process of `uid` once (processes it forks meanwhile need another pass)."""
    for pid in user_processes(uid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def others() -> list[int]:
    """The processes a job left: in bwrap, every process of the namespace but this one; in a chroot slot, every
    process of its uid."""
    if UID is not None:
        return user_processes(UID)
    return [int(p) for p in os.listdir("/proc") if p.isdigit() and p != "1"]


def kill_all() -> bool:
    """Kill and reap every process a job left; whether none is left."""
    deadline = time.monotonic() + REAP_S
    while True:
        if UID is not None:
            kill_user(UID)
        else:
            try:
                os.kill(-1, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            while os.waitpid(-1, os.WNOHANG)[0] > 0:
                pass
        except ChildProcessError:
            pass
        if not others():
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.002)


def reset_tmp() -> bool:
    """Empty /tmp; whether it is empty. Links are removed, never followed."""
    try:
        for name in os.listdir(TMP):
            path = os.path.join(TMP, name)
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.unlink(path)
        return os.listdir(TMP) == []
    except OSError:
        return False


def no_ipc() -> bool:
    """No System V shared memory, message queue or semaphore set exists in the sandbox's IPC namespace. A chroot slot
    has none of its own: there the seccomp filter refuses every System V IPC call instead."""
    if UID is not None:
        return True
    for kind in ("shm", "msg", "sem"):
        with open(f"/proc/sysvipc/{kind}") as f:
            if len(f.read().splitlines()) > 1:
                return False
    return True


def cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def waiting_seconds(pid: int) -> float | None:
    """How long the process has waited on a run queue (from /proc/<pid>/schedstat), or None."""
    try:
        with open(f"/proc/{pid}/schedstat") as f:
            return int(f.read().split()[1]) / 1e9
    except (OSError, ValueError, IndexError):
        return None


def memfd(name: str, data: bytes = b"") -> int:
    fd = os.memfd_create(name)
    os.write(fd, data)
    os.lseek(fd, 0, os.SEEK_SET)
    return fd


def read(fd: int) -> str:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while chunk := os.read(fd, 1 << 20):
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8", errors="replace")


def enter_slot() -> None:
    """Run in a chroot slot's job process between fork and exec."""
    os.chroot(ROOT)
    os.chdir("/tmp")
    os.setgroups([])
    os.setresgid(UID, UID, UID)
    os.setresuid(UID, UID, UID)
    prctl(PR_SET_PDEATHSIG, signal.SIGKILL)  # after the uid change, which clears it
    prctl(PR_SET_NO_NEW_PRIVS, 1)
    prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.addressof(_FILTER))


def run(job: dict, python: str) -> dict:
    for name, content in [("main.py", job["code"]), *job["files"].items()]:
        fd = os.open(os.path.join(TMP, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
        with open(fd, "w", encoding="utf-8") as f:
            f.write(content)
            os.fchmod(fd, 0o444)
            if UID is not None:
                os.fchown(fd, UID, UID)  # the job's own, as in bwrap
    # In bwrap the task limit counts the supervisor too (same uid in the sandbox's user namespace): a chroot slot's
    # job gets as many tasks of its own.
    tasks = job["tasks"] - (UID is not None)
    fds = [memfd("stdin", job["stdin"].encode()), memfd("stdout"), memfd("stderr")]
    try:
        cpu0, wait = cpu_seconds(), None
        t0 = time.monotonic()
        proc = subprocess.Popen([python, "-B", "-c", BOOT, str(job["memory_mb"]), str(job["cpu_s"]), str(job["fsize"]),
                                 str(tasks)], cwd=TMP, stdin=fds[0], stdout=fds[1], stderr=fds[2],
                                preexec_fn=enter_slot if UID is not None else None)
        try:
            returncode = proc.wait(timeout=job["timeout_s"])
            timed_out = False
        except subprocess.TimeoutExpired:
            returncode, timed_out, wait = None, True, waiting_seconds(proc.pid)
        seconds = time.monotonic() - t0
        left_behind = bool(others())
        reaped = kill_all()
        cpu = cpu_seconds() - cpu0
        if returncode is not None and returncode < 0:
            returncode = 128 - returncode  # as bwrap reports a signal death
        stdout, stderr = read(fds[1]), read(fds[2])
    finally:
        for fd in fds:
            os.close(fd)
    clean = reaped and not left_behind and not timed_out and (returncode or 0) < 128
    return {"returncode": returncode, "stdout": stdout, "stderr": stderr, "timed_out": timed_out, "seconds": seconds,
            "cpu_s": cpu, "wait_s": wait, "clean": clean}


def main() -> None:
    global TMP, ROOT, UID, _FILTER, _FILTER_CODE
    requests, responses, python = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    prctl(PR_SET_DUMPABLE, 0)  # not traceable by jobs, /proc entries closed to them
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # no handler at all: init ignores what the namespace sends it
    if len(sys.argv) > 4:  # a chroot slot
        ROOT, UID = sys.argv[4], int(sys.argv[5])
        TMP = os.path.join(ROOT, "tmp")
        with open(int(sys.argv[6]), "rb") as f:
            code = f.read()
        _FILTER_CODE = ctypes.create_string_buffer(code, len(code))
        _FILTER = _Filter(len(code) // 8, ctypes.addressof(_FILTER_CODE))
        prctl(PR_SET_CHILD_SUBREAPER, 1)
        if not (kill_all() and reset_tmp()):  # what an earlier holder of the slot left
            sys.exit("supervisor: the slot's earlier processes or files could not be removed")
    send(responses, {"ready": True})
    while (job := receive(requests)) is not None:
        send(responses, run(job, python))
        send(responses, {"reset": reset_tmp() and no_ipc()})


if __name__ == "__main__":
    main()
