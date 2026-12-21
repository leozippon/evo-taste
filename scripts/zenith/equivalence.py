#!/usr/bin/env python3
"""Whether two machines compute the same problems: the reference values and the reference programs' scores of a fixed
set of problems of every family that may be run (training, selection and the families without a role, never a blind
one), computed on each machine and compared.

  python scripts/zenith/equivalence.py compute OUT.json [--unpinned] [--no-scores] [--builders N]
  python scripts/zenith/equivalence.py compare BASE.json OTHER.json

compute builds every fixed setting of those families from the self-test's development seed, as the self-test does,
and, unless --no-scores, scores the families' four reference programs on them in the sandbox. It writes the OpenBLAS
kernel and the processor, and per problem every reference value (the hidden instances' and the practice ones') and
every program's status, value and score per instance. --unpinned builds with OPENBLAS_CORETYPE unset, so that OpenBLAS
picks the kernel of the processor, which the engine refuses: it shows what the pin changes. Programs in the sandbox
always run the pinned kernel. compare prints one line per family (problems, numbers compared, numbers that differ, the
largest absolute and relative difference, other fields that differ), comparing the programs only when both files
have them, and exits 1 when anything differs.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy

from evotaste import open_tasks
from evotaste.open_tasks import family, problems, selftest
from evotaste.open_tasks.harness import references


def kernel() -> str:
    """The kernel NumPy's OpenBLAS runs, as it reports it."""
    lib = ctypes.CDLL(glob.glob(os.path.join(os.path.dirname(numpy.__file__), "..", "numpy.libs", "*openblas*"))[0])
    lib.scipy_openblas_get_corename64_.restype = ctypes.c_char_p
    return lib.scipy_openblas_get_corename64_().decode()


def processor() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def compute(out: Path, unpinned: bool, scores: bool, builders: int) -> None:
    if unpinned:
        if "OPENBLAS_CORETYPE" in os.environ:
            raise SystemExit("--unpinned needs OPENBLAS_CORETYPE unset before Python starts")
        problems.OPENBLAS_CORETYPE = None  # lifts the builder's refusal for this diagnostic only
    names = open_tasks.families() + sorted(open_tasks.UNASSIGNED)
    t0 = time.time()
    built = list(problems.build(selftest.jobs(names, 0), processes=builders))
    built_s = time.time() - t0
    assessed = references([(family(p["family"]), p) for p in built]) if scores else [{} for _ in built]
    rows = {p["id"]: {"family": p["family"], "anchors": p["anchors"], "practice": p["practice"]["anchors"],
                      **({"programs": {k: {"status": a["status"], "instances": [[x["status"], x["value"], x["score"]]
                                                                              for x in a["instances"]]}
                                       for k, a in s.items()}} if s else {})}
            for p, s in zip(built, assessed)}
    meta = {"kernel": kernel(), "processor": processor(), "families": len(names), "problems": len(rows),
            "build_s": round(built_s), "score_s": round(time.time() - t0 - built_s)}
    out.write_text(json.dumps({"meta": meta, "problems": rows}, sort_keys=True))
    print(json.dumps(meta), flush=True)


def flat(x, path=()):
    if isinstance(x, dict):
        for k in sorted(x):
            yield from flat(x[k], (*path, k))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from flat(v, (*path, i))
    else:
        yield path, x


def number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare(base: dict, other: dict) -> int:
    print(f"base {json.dumps(base['meta'])}\nother {json.dumps(other['meta'])}")
    b, o = base["problems"], other["problems"]
    by_family: dict[str, list[str]] = {}
    for pid in sorted(set(b) | set(o)):
        by_family.setdefault((b.get(pid) or o[pid])["family"], []).append(pid)
    differing = []
    print(f"{'family':26s} {'problems':>8s} {'numbers':>8s} {'differ':>7s} {'max abs':>10s} {'max rel':>10s} other")
    for name, pids in sorted(by_family.items()):
        numbers = diff = 0
        max_abs = max_rel = 0.0
        other_fields = []
        for pid in pids:
            if pid not in b or pid not in o:
                other_fields.append(f"{pid} only in {'base' if pid in b else 'other'}")
                continue
            keys = [k for k in ("anchors", "practice", "programs") if k in b[pid] and k in o[pid]]
            x, y = (dict(flat({k: r[pid][k] for k in keys})) for r in (b, o))
            for path in sorted(set(x) | set(y), key=str):
                u, v = x.get(path), y.get(path)
                if number(u) and number(v):
                    numbers += 1
                    if u != v:
                        diff += 1
                        max_abs = max(max_abs, abs(u - v))
                        max_rel = max(max_rel, abs(u - v) / max(abs(u), abs(v)))
                elif u != v:
                    other_fields.append(f"{pid} {'/'.join(map(str, path))}: {u!r} != {v!r}")
        if diff or other_fields:
            differing.append(name)
        print(f"{name:26s} {len(pids):8d} {numbers:8d} {diff:7d} {max_abs:10.3g} {max_rel:10.3g} "
              + "; ".join(other_fields[:3]) + (f" (+{len(other_fields) - 3})" if len(other_fields) > 3 else ""))
    print(f"{len(by_family)} families, {len(by_family) - len(differing)} identical"
          + (f"; differing: {', '.join(differing)}" if differing else ""))
    return 1 if differing else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("out", type=Path)
    c.add_argument("--unpinned", action="store_true")
    c.add_argument("--no-scores", action="store_true")
    c.add_argument("--builders", type=int, default=problems.WORKERS, help="processes that build problems (speed only)")
    m = sub.add_parser("compare")
    m.add_argument("base", type=Path)
    m.add_argument("other", type=Path)
    args = ap.parse_args()
    if args.cmd == "compute":
        compute(args.out, args.unpinned, not args.no_scores, args.builders)
    else:
        sys.exit(compare(*(json.loads(p.read_text()) for p in (args.base, args.other))))


if __name__ == "__main__":
    main()
