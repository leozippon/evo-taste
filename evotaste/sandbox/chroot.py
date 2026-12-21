"""The root trees of the chroot sandbox, for containers where the process is root and namespaces are forbidden (the
Zenith platform). Selected by EVOTASTE_SANDBOX=chroot (host.py); never a fallback for bwrap.

A sandbox of this kind is a slot: a numbered unprivileged uid and gid of its own (UID_BASE + slot) and a root tree
of its own, held through an exclusive lock on the slot's lock file for as long as the sandbox lives, so that slots
are unique on the machine across processes. A slot's tree is a hard-linked copy of one template, built on the
container's own root file system on first use: the interpreter's directory (sys.base_prefix), the virtual
environment's interpreter links, pyvenv.cfg and its NumPy and SciPy (the only packages a program may import), the
system libraries these load (as ldd lists them, at their own paths), the device nodes null, zero, full, random and
urandom, and an empty /tmp owned by the slot's uid, the only writable place. Every other file is owned by root and
not writable by others; the template is rebuilt when the interpreter or the NumPy or SciPy version changes, a slot
when its tree is older than the template.
"""

from __future__ import annotations

import fcntl
import importlib.metadata
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

BASE = Path("/var/lib/evotaste-sandbox")  # on the container's root file system, rebuilt in every new container
UID_BASE = 1_500_000  # slot k runs as uid and gid UID_BASE + k: owned by nothing outside the slot's /tmp
SLOTS = 64  # sandboxes at a time on one machine, all processes together
PACKAGES = ("numpy", "scipy")  # what programs may import besides the standard library (harness.HARNESS)
DEVICES = {"null": (1, 3), "zero": (1, 5), "full": (1, 7), "random": (1, 8), "urandom": (1, 9)}
FORMAT = 1  # bump with every change of what a tree holds
_STAMP = ".stamp"
_prepared = threading.Lock()


@dataclass
class Slot:
    uid: int
    root: Path  # the slot's tree
    lock: int  # descriptor of the slot's lock file, held while the sandbox lives

    def release(self) -> None:
        os.close(self.lock)


def _stamp() -> str:
    return json.dumps({"format": FORMAT, "python": sys.version, "prefix": sys.prefix, "base_prefix": sys.base_prefix,
                       **{p: importlib.metadata.version(p) for p in PACKAGES}}, sort_keys=True)


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except FileNotFoundError:
        return None


def _copy_into(root: Path, src: Path) -> None:
    """Copy `src` (a file, symlink or directory) to the same absolute path under `root`, keeping modification times
    (compiled modules are checked against their sources' times)."""
    dst = root / src.relative_to("/")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir() and not src.is_symlink():
        shutil.copytree(src, dst, symlinks=True)
    else:
        shutil.copy2(src, dst, follow_symlinks=False)


def _links(path: Path) -> list[Path]:
    """Every symbolic link met while resolving the absolute `path` (uv's venv interpreter links to a minor-version
    link of the interpreter's directory, say)."""
    found, todo = [], [path]
    while todo:
        p = todo.pop()
        for i in range(2, len(p.parts) + 1):
            head = Path(*p.parts[:i])
            if head.is_symlink():
                found.append(head)
                todo.append(Path(os.path.normpath(head.parent / os.readlink(head) / Path(*p.parts[i:]))))
                break
    return found


def _libraries(root: Path) -> set[str]:
    """The host's libraries that the tree's ELF files load, as ldd names them (the dynamic loader included), but
    not those the host preloads (LD_PRELOAD, /etc/ld.so.preload: neither applies inside the tree)."""
    elves = [str(p) for p in root.rglob("*") if p.is_file() and not p.is_symlink()
             and (".so" in p.name or p.parent.name == "bin") and p.open("rb").read(4) == b"\x7fELF"]
    out = subprocess.run(["ldd", *elves], capture_output=True, text=True).stdout  # nonzero for static files
    preloaded = set(((_read(Path("/etc/ld.so.preload")) or "") + " " + os.environ.get("LD_PRELOAD", ""))
                    .replace(":", " ").split())
    found = set()
    for line in out.splitlines():
        if not line.startswith("\t"):
            continue
        path = line.split("=>")[-1].strip().split(" (")[0]
        if path.startswith("/") and not path.startswith(str(root)) and path not in preloaded:
            found.add(path)
    return found


def _build(template: Path) -> None:
    """Build the template tree at `template` (which must not exist)."""
    prefix, base = Path(sys.prefix), Path(sys.base_prefix)
    if prefix == base:
        raise RuntimeError("sandbox: the chroot sandbox copies a virtual environment's interpreter; run from one")
    template.mkdir(mode=0o755, parents=True)
    for name in ("bin", "lib", "lib64", "sbin"):  # the merged-usr links, as the host has them
        if Path("/", name).is_symlink():
            os.symlink(os.readlink(Path("/", name)), template / name)
    _copy_into(template, base)
    _copy_into(template, prefix / "pyvenv.cfg")
    home = next(line.split("=", 1)[1].strip() for line in (prefix / "pyvenv.cfg").read_text().splitlines()
                if line.split("=")[0].strip() == "home")
    links = {*_links(prefix / "bin" / "python"), *_links(Path(home)), *_links(prefix / "lib64")}
    for link in sorted(links, key=lambda p: len(p.parts)):  # a link to a directory before links within it
        if not (template / link.relative_to("/")).is_symlink():
            _copy_into(template, link)
    site = Path(next(p for p in sys.path if p.startswith(sys.prefix) and p.endswith("site-packages")))
    for package in PACKAGES:  # each distribution's top-level entries: the package, its .libs and its dist-info
        files = importlib.metadata.distribution(package).files
        for top in sorted({f.parts[0] for f in files if f.parts[0] != ".."}):  # not its scripts in bin/
            if (site / top).exists():
                _copy_into(template, site / top)
    for lib in sorted(_libraries(template)):
        dst = template / os.path.realpath(os.path.dirname(lib)).lstrip("/") / os.path.basename(lib)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(os.path.realpath(lib), dst)
    (template / "dev").mkdir(mode=0o755, exist_ok=True)  # exists when the venv lives under /dev/shm
    for name, (major, minor) in DEVICES.items():
        os.mknod(template / "dev" / name, 0o666 | stat.S_IFCHR, os.makedev(major, minor))
        os.chmod(template / "dev" / name, 0o666)
    for path in [template, *template.rglob("*")]:  # root's, and writable by root only; no set-id bits
        if not path.is_symlink():
            mode = path.lstat().st_mode
            if not stat.S_ISCHR(mode):
                os.chmod(path, stat.S_IMODE(mode) & 0o755)
    (template / _STAMP).write_text(_stamp())


def prepare() -> Path:
    """The template tree, built if it is missing or stale. Raises RuntimeError when this process cannot run chroot
    sandboxes."""
    if os.geteuid() != 0:
        raise RuntimeError("sandbox: EVOTASTE_SANDBOX=chroot needs a process running as root (a container that "
                           "forbids namespaces); use bwrap elsewhere")
    template = BASE / "template"
    with _prepared:
        try:
            BASE.mkdir(mode=0o700, parents=True, exist_ok=True)
            with open(BASE / "lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if _read(template / _STAMP) != _stamp():
                    shutil.rmtree(BASE / "template.new", ignore_errors=True)
                    _build(BASE / "template.new")
                    shutil.rmtree(template, ignore_errors=True)
                    os.rename(BASE / "template.new", template)
        except OSError as e:
            raise RuntimeError(f"sandbox: cannot build the chroot sandbox's tree under {BASE}: {e}") from e
    return template


def acquire() -> Slot:
    """A free slot, its tree up to date and its /tmp owned by its uid. What an earlier holder that died left there,
    processes and files, the slot's supervisor removes before it reports ready."""
    template = prepare()
    stamp = (template / _STAMP).read_text()
    (BASE / "slots").mkdir(mode=0o700, exist_ok=True)
    for k in range(SLOTS):
        fd = os.open(BASE / "slots" / f"{k}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        try:
            uid, root = UID_BASE + k, BASE / "slots" / str(k)
            if _read(root / _STAMP) != stamp:
                shutil.rmtree(root, ignore_errors=True)
                subprocess.run(["cp", "-al", str(template), str(root)], check=True)
                (root / "tmp").mkdir(mode=0o700)
                os.chown(root / "tmp", uid, uid)  # emptied by the supervisor once the uid has no process left
            return Slot(uid, root, fd)
        except BaseException:
            os.close(fd)
            raise
    raise RuntimeError(f"sandbox: all {SLOTS} chroot slots of this machine are in use")
