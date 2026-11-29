"""Running a program on hidden instances in the sandbox and scoring what it returns.

Each instance is one sandbox run (`evotaste.verify.run_python`, the code verifier's runner, used as it is): a fresh
interpreter runs HARNESS as main.py, which reads the instance, blocks the clocks for the program's own code (the
`time` module's clocks and present-time calendar functions, CPU-time accounts and timer signals), lets nothing
but the standard library, NumPy and SciPy be imported (the statement's libraries), imports the program (solution.py),
seeds the global generators of `random` and `numpy.random`, calls the function and writes its return value as JSON to
the real standard output (the program's own output goes to standard error). Nothing of the program runs in the host's
interpreter; the host only reads the JSON value and checks it against its own copy of the instance, so a program that
changes its arguments changes nothing the scorer reads, and malformed output written in the harness's place is a crash.
The harness also makes SciPy's HiGHS solvers single-threaded (their default thread pool exceeds the sandbox's
task limit and aborts).

Time is CPU time, as in the code verifier: the run's CPU-time limit is the instance's limit (the kernel stops the
process there), and a run whose processes together used more is late too. The wall clock only stops programs that
sleep or block (a decided timeout); a run starved of CPU is repeated by the runner and, if it stays starved, is
undecided, which the caller must not score: `evaluate` raises `Undecided` instead.

Determinism: the first instance is run twice, in two fresh processes. If the two runs disagree (another answer, or one
fails and the other does not, except that one run being late makes that instance late), the program is not
reproducible and every instance scores 0.
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
from dataclasses import dataclass

from evotaste.open_tasks.core import Family, Invalid, score
from evotaste.verify import run_python
from evotaste.verify.wrappers import Unclosed, python_blocks

# The outcomes of an attempt; "cut off" (the answer reached the token limit, so its program is not run) is set by the
# census.
OUTCOMES = ("ok", "cut off", "no program", "crash", "late", "invalid", "nondeterministic")
CPU_EXHAUSTED = 128 + 24  # exit status of a run stopped by SIGXCPU at its CPU-time limit
KILLED = 128 + 9
RETRIES = 2  # further tries of a run that came back undecided (each is itself up to three sandbox runs)
ERROR_CHARS = 300

HARNESS = r'''
import json, os, random, resource, signal, sys, time
import numpy

_out = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)  # whatever the program prints goes to standard error
with open("/tmp/instance.json") as _f:
    _spec = json.load(_f)
os.unlink("/tmp/instance.json")  # the program receives its arguments and nothing else
_OWN = ("/tmp/solution.py", "<string>")  # the program's code, and code it compiled from a string (eval, exec)


def _guarded(real, reads=lambda args: True):
    """`real`, raising when the program's own code calls it in a way that reads a clock (`reads` of the arguments)."""
    def clock(*args, **kwargs):
        if reads(args) and sys._getframe(1).f_code.co_filename in _OWN:
            raise RuntimeError("the clock is not available to the program")
        return real(*args, **kwargs)
    return clock


# the clocks, the calendar functions when they read the present time, CPU-time accounts and timer signals
for _module, _names, _reads in (
        (time, ("time", "time_ns", "perf_counter", "perf_counter_ns", "monotonic", "monotonic_ns", "process_time",
                "process_time_ns", "thread_time", "thread_time_ns", "clock_gettime", "clock_gettime_ns"), None),
        (time, ("localtime", "gmtime", "ctime"), lambda args: not args or args[0] is None),
        (time, ("asctime",), lambda args: not args),
        (time, ("strftime",), lambda args: len(args) < 2),
        (os, ("times",), None), (resource, ("getrusage",), None), (signal, ("setitimer", "getitimer", "alarm"), None)):
    for _name in _names:
        setattr(_module, _name, _guarded(getattr(_module, _name), _reads or (lambda args: True)))


class _OneThreadHighs:
    """SciPy's HiGHS (linprog, milp) sizes its thread pool by the host's CPUs, more threads than a sandbox job may
    start, and aborts: when SciPy loads its HiGHS entry point, wrap it so that HiGHS uses one thread unless asked
    otherwise."""
    NAME = "scipy.optimize._highspy._highs_wrapper"

    def find_spec(self, name, path, target=None):
        if name != self.NAME:
            return None
        spec = next(s for s in (f.find_spec(name, path, target) for f in sys.meta_path if f is not self) if s)
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            solve = module._highs_wrapper

            def one_thread(*args, **kwargs):
                if "options" in kwargs:
                    kwargs["options"] = {"threads": 1, **kwargs["options"]}
                else:
                    args = (*args[:-1], {"threads": 1, **args[-1]})
                return solve(*args, **kwargs)

            module._highs_wrapper = one_thread

        spec.loader.exec_module = exec_module
        return spec


_STATED = sys.stdlib_module_names | {"numpy", "scipy", "solution"}


def _stated(name):
    top = name.partition(".")[0]
    return (top in _STATED or top.startswith("_sysconfigdata_")  # the standard library's generated build settings
            or top == "cython_runtime" or top.startswith("_cython_"))  # what NumPy's and SciPy's compiled code shares


class _StatedOnly:
    """The statement's libraries only: wraps an import finder so that it finds nothing outside the standard library,
    NumPy and SciPy, whoever asks (the program, directly or through its own code, finds such a module missing, as an
    ordinary import error; NumPy's and SciPy's optional imports of other packages fail as if those were absent)."""
    def __init__(self, finder):
        self._finder = finder

    def find_spec(self, name, path=None, target=None):
        return self._finder.find_spec(name, path, target) if _stated(name) else None

    def __getattr__(self, attr):
        return getattr(self._finder, attr)


sys.meta_path[:] = [_StatedOnly(_f) for _f in sys.meta_path]
for _name in [_m for _m in sys.modules if not _stated(_m) and _m != "__main__"]:
    del sys.modules[_name]  # loaded at start-up by the environment's .pth files
sys.meta_path.insert(0, _OneThreadHighs())  # after the wrapping: it finds one SciPy module, through the others


def _plain(o):
    if isinstance(o, (numpy.ndarray, numpy.generic)):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not a list, number or string")


def _main():
    scope = {"args": _spec.pop("args"), "hidden": _spec.pop("hidden")}
    if _spec["prepare"]:
        exec(_spec["prepare"], scope)
    import solution
    fn = getattr(solution, _spec["function"])
    random.seed(_spec["seed"])
    numpy.random.seed(_spec["seed"])
    return fn(*scope["args"], _spec["seed"])


try:
    _text = json.dumps({"ok": True, "answer": _main()}, default=_plain)
except BaseException as _e:
    _text = json.dumps({"ok": False, "error": (type(_e).__name__ + ": " + str(_e))[:300]})
_out.write(_text)
_out.flush()
os._exit(0)
'''


class Undecided(Exception):
    """A sandbox run that says nothing about the program (starved of CPU, or the sandbox failed), even after retries:
    the attempt cannot be scored now."""


def defined_functions(program: str) -> set[str]:
    try:
        tree = ast.parse(program)
    except (SyntaxError, ValueError):
        return set()
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def extract_program(text: str, function: str) -> str | None:
    """The program of a response, as the code verifier takes it: the last closed Python block; if there are several
    and the last does not define the function, all Python blocks in order (a solution followed by an example); None
    when there is no closed block or the last opening fence is unclosed."""
    blocks = python_blocks(text)
    if isinstance(blocks, Unclosed) or not blocks or not blocks[-1].content.strip():
        return None
    last = blocks[-1].content
    if len(blocks) > 1 and function not in defined_functions(last):
        return "\n\n".join(b.content for b in blocks)
    return last


@dataclass(frozen=True)
class Run:
    """One sandbox run of a program on one instance."""
    status: str  # ok | invalid | crash | late
    answer: str | None  # the JSON return value, canonical (for the determinism check)
    value: float | None  # the objective value when ok
    cpu_s: float
    error: str | None


def _short(text: str) -> str:
    return text.strip()[-ERROR_CHARS:]


def run_once(fam: Family, program: str, instance: dict, seed: int, limit_s: float, memory_mb: int) -> Run:
    payload = fam.payload(instance) | {"function": fam.function, "seed": seed, "prepare": fam.prepare}
    for _ in range(1 + RETRIES):
        r = run_python(HARNESS, files={"solution.py": program, "instance.json": json.dumps(payload)},
                       timeout_s=limit_s, memory_mb=memory_mb)
        if not r.undecided:
            break
    else:
        raise Undecided(f"{fam.name}: {r.stderr}")
    if r.timed_out:
        return Run("late", None, None, r.cpu_s, "slept or blocked past the wall clock")
    if r.returncode == CPU_EXHAUSTED or (r.returncode == KILLED and r.cpu_s >= limit_s) or r.cpu_s > limit_s:
        return Run("late", None, None, r.cpu_s, f"used {r.cpu_s:.2f} s of CPU time")
    if r.returncode != 0:
        return Run("crash", None, None, r.cpu_s, f"exit status {r.returncode}: {_short(r.stderr)}")
    try:  # the output is untrusted: the program may have ended the process or written over the harness's output
        out = json.loads(r.stdout)
        if not out["ok"]:
            return Run("crash", None, None, r.cpu_s, str(out.get("error"))[:ERROR_CHARS])
        answer = out["answer"]
        canonical = json.dumps(answer, sort_keys=True)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return Run("crash", None, None, r.cpu_s, "no answer: the program ended the process or wrote over the "
                   "harness's output")
    try:
        value = fam.value(instance, answer)
    except Invalid as e:
        return Run("invalid", canonical, None, r.cpu_s, str(e)[:ERROR_CHARS])
    return Run("ok", canonical, value, r.cpu_s, None)


def agree(first: Run, repeat: Run) -> tuple[Run, bool]:
    """The first instance's result from its two runs, and whether the program was reproducible: the same outcome and
    answer, or one run late (CPU time near the limit: the instance is late, which says nothing against determinism)."""
    if (first.status, first.answer) == (repeat.status, repeat.answer):
        return first, True
    if "late" in (first.status, repeat.status):
        return (first if first.status == "late" else repeat), True
    return first, False


class Runner:
    """Scores programs on problems' hidden instances, `workers` sandbox runs at a time (each worker thread keeps its
    own sandbox)."""

    def __init__(self, workers: int, time_limit_s: float, memory_mb: int):
        self.limit_s, self.memory_mb = time_limit_s, memory_mb
        self.pool = concurrent.futures.ThreadPoolExecutor(workers, thread_name_prefix="open-tasks-sandbox")

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)

    def evaluate(self, jobs: list[tuple[Family, dict, str | None]]) -> list[dict]:
        """Per job (family, problem, program or None), the attempt's scores. A problem is a dict with `instances`
        (each with its `seed`) and `anchors` ([t, r] per instance). Raises Undecided if a run stays undecided."""
        futures = {}
        for j, (fam, problem, program) in enumerate(jobs):
            if program is None:
                continue
            for i, inst in enumerate(problem["instances"]):
                futures[(j, i, 0)] = self.pool.submit(run_once, fam, program, inst["instance"], inst["seed"],
                                                      self.limit_s, self.memory_mb)
            first = problem["instances"][0]
            futures[(j, 0, 1)] = self.pool.submit(run_once, fam, program, first["instance"], first["seed"],
                                                  self.limit_s, self.memory_mb)
        runs = {key: f.result() for key, f in futures.items()}
        return [assemble(fam, problem, [runs.get((j, i, 0)) for i in range(len(problem["instances"]))],
                         runs.get((j, 0, 1)))
                for j, (fam, problem, _) in enumerate(jobs)]


def assemble(fam: Family, problem: dict, runs: list[Run | None], repeat: Run | None) -> dict:
    """The record of one attempt's scoring: per instance its status, value, score, CPU time and error; whether the
    program was reproducible; the attempt's score (the mean over instances) and whether every instance was valid."""
    k = len(problem["instances"])
    if runs[0] is None:
        return {"status": "no program", "valid": False, "reproducible": None, "score": 0.0, "instances": [],
                "repeat": None}
    first, reproducible = agree(runs[0], repeat)
    runs = [first, *runs[1:]]
    out = []
    for run, (t, r) in zip(runs, problem["anchors"]):
        s = score(fam, run.value, t, r) if run.status == "ok" and reproducible else 0.0
        out.append({"status": run.status, "value": run.value, "score": s, "cpu_s": round(run.cpu_s, 3),
                    "error": run.error})
    statuses = [x["status"] for x in out]
    status = ("nondeterministic" if not reproducible else
              "ok" if all(s == "ok" for s in statuses) else next(s for s in statuses if s != "ok"))
    return {"status": status, "valid": status == "ok", "reproducible": reproducible,
            "score": sum(x["score"] for x in out) / k, "instances": out,
            "repeat": {"status": repeat.status, "cpu_s": round(repeat.cpu_s, 3), "error": repeat.error}}
