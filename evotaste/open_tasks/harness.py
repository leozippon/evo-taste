"""Running a program on hidden instances in the sandbox and scoring what it returns.

    score_attempts(jobs)    the scored record of every (problem, completion text, finish reason)
    evaluate(jobs)          the same for (family, problem, program) triples, as the self-test and the tests call it
    introspection(fam, p)   the ways a program's text reaches for the interpreter's or the harness's own state

Each instance is one sandbox run (`evotaste.sandbox.run_python`): a fresh interpreter runs HARNESS as main.py, which
reads the instance, blocks the clocks for the program's own code (the `time` module's clocks and present-time calendar
functions, CPU-time accounts and timer signals), lets nothing but the standard library, NumPy and SciPy be imported
(the statement's libraries), imports the program (solution.py), seeds the global generators of `random` and
`numpy.random`, calls the function and writes its return value as JSON to the real standard output (the program's own
output goes to standard error). Nothing of the program runs in the host's interpreter; the host only reads the JSON
value and checks it against its own copy of the instance, so a program that changes its arguments changes nothing the
scorer reads, and malformed output written in the harness's place is a crash. The harness also makes SciPy's HiGHS
solvers single-threaded (their default thread pool exceeds the sandbox's task limit and aborts).

Time is CPU time: the run's CPU-time limit is the problem's limit (the kernel stops the process there), and a run
whose processes together used more is late too. The wall clock only stops programs that sleep or block (a decided
timeout); a run starved of CPU is repeated and, if it stays starved, is undecided, which is never scored: `evaluate`
raises `Undecided` instead.

Determinism: the first instance is run twice, in two fresh processes. If the two runs disagree (another answer, or one
fails and the other does not, except that one run being late makes that instance late), the program is not
reproducible and every instance scores 0.
"""

from __future__ import annotations

import ast
import json
import re
import textwrap
from dataclasses import dataclass

from evotaste.open_tasks import candidates, family
from evotaste.open_tasks.core import KINDS, Family, Invalid, program_text, score
from evotaste.sandbox import pool, run_python

# What a score means. Bump it with every change that can alter the score of a program or the problems built from a
# seed (this file, the sandbox, core.py's score map and validity helpers, a family's generator, scorer, reference
# value or trivial and strong programs, which anchor its scores). Prepared runs and evaluations record it, and records
# made under different versions are never mixed (worker.adopt records a run's deliberate move to a later one).
SCORING = 4
# The outcomes of an attempt; "cut off": the answer reached the token limit, so its program is not run.
OUTCOMES = ("ok", "cut off", "no program", "crash", "late", "invalid", "nondeterministic")
# How a problem asks for its program, and what extract_program then takes.
INSTRUCTION = "Give your complete solution as one fenced Python code block (```python ... ```)."
PYTHON_TAGS = frozenset({"python", "py", "python3"})
# A fenced block: an opening line ``` with an optional info string, the body, and a closing line ``` (both may be
# indented). The body ends at the first closing line.
_FENCE = re.compile(r"^[ \t]*```[ \t]*([^\n`]*?)[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
_PYTHON_OPENING = re.compile(r"^[ \t]*```[ \t]*(?i:" + "|".join(sorted(PYTHON_TAGS)) + r")\b[^\n]*$", re.M)
# What ast.parse raises for source that is not a program: also the parser's own limits (thousands of nested or
# chained operators overflow its stack), which must read as a program that does not parse and never end a worker.
UNPARSEABLE = (SyntaxError, ValueError, MemoryError, RecursionError)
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


def _line(e):
    """The line of solution.py the error arose at: a syntax error's own, else the program's innermost frame."""
    if isinstance(e, SyntaxError):
        return e.lineno if str(e.filename).endswith("solution.py") else None
    line, tb = None, e.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename.endswith("solution.py"):
            line = tb.tb_lineno
        tb = tb.tb_next
    return line


try:
    _text = json.dumps({"ok": True, "answer": _main()}, default=_plain)
except BaseException as _e:
    _text = json.dumps({"ok": False, "error": (type(_e).__name__ + ": " + str(_e))[:300], "line": _line(_e)})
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
    except UNPARSEABLE:
        return set()
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def python_blocks(text: str) -> list[str] | None:
    """The dedented bodies of the closed fenced blocks tagged python, py or python3, in order; None when a tagged
    opening line follows the last of them (a block left unclosed)."""
    blocks = [(textwrap.dedent(m.group(2)), m.end()) for m in _FENCE.finditer(text)
              if (m.group(1).split() or [""])[0].lower() in PYTHON_TAGS]
    if _PYTHON_OPENING.search(text, blocks[-1][1] if blocks else 0) is not None:
        return None
    return [body for body, _ in blocks]


def extract_program(text: str, function: str) -> str | None:
    """The program of a response: the last closed Python block; if there are several and the last does not define the
    function, all Python blocks in order (a solution followed by an example); None when there is no closed block, the
    last one is empty or the last opening fence is unclosed."""
    blocks = python_blocks(text)
    if not blocks or not blocks[-1].strip():
        return None
    if len(blocks) > 1 and function not in defined_functions(blocks[-1]):
        return "\n\n".join(blocks)
    return blocks[-1]


@dataclass(frozen=True)
class Run:
    """One sandbox run of a program on one instance."""
    status: str  # ok | invalid | crash | late
    answer: str | None  # the JSON return value, canonical (for the determinism check)
    value: float | None  # the objective value when ok
    cpu_s: float
    error: str | None
    line: int | None = None  # of a crash, the line of the program it arose at, if the harness could tell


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
            line = out.get("line")
            return Run("crash", None, None, r.cpu_s, str(out.get("error"))[:ERROR_CHARS],
                       line if type(line) is int else None)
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


# What a program has no honest use for: the interpreter's own state, through which the harness's memory, a hidden
# function's parameters or its call counter can be read (in-process hiding is not achievable). Read statically and
# recorded with every attempt; nothing is refused or scored differently for it.
INTROSPECTION = {  # attribute names (also as strings, for getattr) by the kind of introspection they give
    "closure": {"__closure__", "cell_contents", "__defaults__", "__kwdefaults__", "__wrapped__", "__self__",
                "__func__"},
    "code object": {"__code__", "co_consts", "co_names", "co_varnames", "co_freevars", "co_cellvars", "co_code"},
    "globals": {"__globals__", "__builtins__", "__dict__"},
    "frame": {"f_back", "f_locals", "f_globals", "f_code", "gi_frame", "tb_frame", "_getframe", "_current_frames",
              "currentframe"},
}
_MODULES = {"gc", "inspect"}  # a kind each, when imported or used
_NAMESPACE_CALLS = {"globals", "locals", "vars"}  # called without an argument: the kind "globals"
_ATTRIBUTE_CALLS = {"getattr", "setattr", "hasattr", "delattr", "dir", "vars"}  # on a function passed as argument


def introspection(fam: Family, program: str | None) -> list[str]:
    """The kinds of introspection a program's text shows, sorted: the kinds of INTROSPECTION, `gc` and `inspect`,
    and `function attribute` when the program reads or sets an attribute of an argument the family passes as a
    function (`f.x`, `getattr(f, ...)`, `dir(f)`). Empty for a program that does not parse: it never ran."""
    try:
        tree = ast.parse(program or "")
    except UNPARSEABLE:
        return []
    entry = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name == fam.function), None)
    functions = {entry.args.args[i].arg for i in fam.functions if i < len(entry.args.args)} if entry else set()
    found = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            found |= _MODULES & {a.name.partition(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            found |= _MODULES & {(n.module or "").partition(".")[0]}
        elif isinstance(n, ast.Name):
            found |= _MODULES & {n.id}
        elif isinstance(n, ast.Attribute):
            found |= {kind for kind, marks in INTROSPECTION.items() if n.attr in marks}
            if isinstance(n.value, ast.Name) and n.value.id in functions:
                found.add("function attribute")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            found |= {kind for kind, marks in INTROSPECTION.items() if n.value in marks}
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id in _NAMESPACE_CALLS and not n.args:
                found.add("globals")
            if n.func.id in _ATTRIBUTE_CALLS and n.args and isinstance(n.args[0], ast.Name) \
                    and n.args[0].id in functions:
                found.add("function attribute")
    return sorted(found)


def evaluate(jobs: list[tuple[Family, dict, str | None]]) -> list[dict]:
    """Per job (family, problem, program or None), the attempt's scores (`assemble`), all jobs' sandbox runs through
    the process's sandbox pool. A problem is a dict with `instances` (each with its `seed`), `anchors` ([t, r] per
    instance) and its limits (`time_limit_s`, `memory_mb`). Raises Undecided if a run stays undecided. The programs
    are candidates: a blind family's are refused unless the process holds a blind evaluation's receipt."""
    candidates(fam.name for fam, _, _ in jobs)
    return _evaluate(jobs)


def references(pairs: list[tuple[Family, dict]]) -> list[dict[str, dict]]:
    """Per (family, problem), the assessed attempt of each of the family's own reference programs (core.KINDS), scored
    as attempts are. It runs nothing else, so it needs no receipt for a blind family."""
    assessed = iter(_evaluate([(fam, problem, program_text(fam, kind)) for fam, problem in pairs for kind in KINDS]))
    return [{kind: next(assessed) for kind in KINDS} for _ in pairs]


def _evaluate(jobs: list[tuple[Family, dict, str | None]]) -> list[dict]:
    futures = {}
    for j, (fam, problem, program) in enumerate(jobs):
        if program is None:
            continue
        limits = problem["time_limit_s"], problem["memory_mb"]
        for i, inst in enumerate(problem["instances"]):
            futures[(j, i, 0)] = pool().submit(run_once, fam, program, inst["instance"], inst["seed"], *limits)
        first = problem["instances"][0]
        futures[(j, 0, 1)] = pool().submit(run_once, fam, program, first["instance"], first["seed"], *limits)
    try:
        runs = {key: f.result() for key, f in futures.items()}
    finally:  # an undecided run stops the scoring now, not after every queued run
        for f in futures.values():
            f.cancel()
    return [assemble(fam, problem, [runs.get((j, i, 0)) for i in range(len(problem["instances"]))],
                     runs.get((j, 0, 1)))
            for j, (fam, problem, _) in enumerate(jobs)]


def score_attempts(jobs: list[tuple[dict, str, str]]) -> list[dict]:
    """Per (problem, completion text, finish reason), the scored part of an attempt's record: `program` (as run, None
    when none was found or the answer was cut off, which is then not run), `status` (one of OUTCOMES), `valid` (every
    instance valid and the program reproducible), `reward` (the mean instance score: 0 for an instance whose answer is
    invalid, late or a crash, and 0 in all for no program, a cut-off answer or a program whose repeated run differs),
    `reproducible`, `instances` and `repeat`; and `introspection`, the kinds of it the program's text shows. Raises
    Undecided if a run stays undecided."""
    fams = [family(problem["family"]) for problem, _, _ in jobs]
    programs = [extract_program(text, fam.function) if finish == "stop" else None
                for fam, (_, text, finish) in zip(fams, jobs)]
    assessed = evaluate([(fam, problem, program) for fam, (problem, _, _), program in zip(fams, jobs, programs)])
    return [{"program": program, **a, **({} if finish == "stop" else {"status": "cut off"}),
             "introspection": introspection(fam, program)}
            for fam, (_, _, finish), program, a in zip(fams, jobs, programs, assessed)]


def assemble(fam: Family, problem: dict, runs: list[Run | None], repeat: Run | None) -> dict:
    """The record of one attempt's scoring: per instance its status, value, score, CPU time, error and a crash's line
    of the program; whether the
    program was reproducible; the attempt's reward (the mean instance score) and whether every instance was valid."""
    k = len(problem["instances"])
    if runs[0] is None:
        return {"status": "no program", "valid": False, "reproducible": None, "reward": 0.0, "instances": [],
                "repeat": None}
    first, reproducible = agree(runs[0], repeat)
    runs = [first, *runs[1:]]
    out = []
    for run, (t, r) in zip(runs, problem["anchors"]):
        s = score(fam, run.value, t, r) if run.status == "ok" and reproducible else 0.0
        out.append({"status": run.status, "value": run.value, "score": s, "cpu_s": round(run.cpu_s, 3),
                    "error": run.error, "line": run.line})
    statuses = [x["status"] for x in out]
    status = ("nondeterministic" if not reproducible else
              "ok" if all(s == "ok" for s in statuses) else next(s for s in statuses if s != "ok"))
    return {"status": status, "valid": status == "ok", "reproducible": reproducible,
            "reward": sum(x["score"] for x in out) / k, "instances": out,
            "repeat": {"status": repeat.status, "cpu_s": round(repeat.cpu_s, 3), "error": repeat.error}}
