"""What every open-task family provides, and what they share: strict validity helpers, the score map, the reference
programs and the statement.

A family (`Family`) is a kind of optimisation problem that asks for a function. Its parameter settings make the
problems of the family; a seeded generator makes the instances of a setting. An instance is a dict holding the
function's arguments under their names and, under other keys, what only the scorer sees (a planted optimum, the
parameters of a hidden function). The scorer is `Family.value(instance, answer)`: the objective value of a valid answer,
or `Invalid` with the first condition the answer breaks. Answers reach it as JSON values (a program's return value
after the harness's conversion), so validity is checked on plain lists, ints, floats and strings, strictly: an int is
never a bool or a float.

The score of a valid answer on an instance is a monotone map of its gap to the instance's reference value R, set so
that the family's trivial program scores TRIVIAL_SCORE (see `score`). R is the family's own: an optimum known by
construction, a bound, or the family's strong program run on the host with more effort than a candidate gets.
"""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

PROGRAMS = Path(__file__).resolve().parent / "programs"
KINDS = ("trivial", "standard", "strong", "invalid")  # the reference programs of every family
TRIVIAL_SCORE = 0.3  # the score of the trivial program's answer, on every instance
FLOOR = 0.01  # the least score of a valid answer
BANDS = {"trivial": (0.2, 0.4), "standard": (0.6, 0.8), "strong": (0.9, 1.0), "invalid": (0.0, 0.0)}


class Invalid(Exception):
    """An answer that breaks a validity condition; the message says which."""


@dataclass(frozen=True)
class Argument:
    name: str
    type: str  # as written in the signature
    text: str  # what it is, for the statement


@dataclass(frozen=True)
class Family:
    name: str
    module: str  # the module's short name: programs/<module>/ holds the reference programs
    function: str  # the name of the function a program defines
    arguments: tuple[Argument, ...]  # in call order; the seed follows them
    returns: str  # the return type, as written in the signature
    task: str  # what the function computes and the objective, for the statement
    answer: str  # what to return, for the statement
    validity: tuple[str, ...]  # the conditions of a valid answer, for the statement
    better: str  # "for fewer bins": completes "a valid answer scores between 0 and 1, higher ..."
    example: str  # a small example call and a valid answer, explained
    sense: str  # "min" or "max"
    relative: bool  # the gap is relative to |R| (else absolute, for a reference value of 0)
    epsilon: float  # resolution of the score map, in gap units
    settings: dict[str, dict]  # setting name -> generator parameters
    describe: Callable[[dict], str]  # the hidden instances of a setting in words (kind and size)
    generate: Callable[[dict, int], dict]  # parameters, seed -> instance
    value: Callable[[dict, object], float]  # instance, answer (JSON value) -> objective value; raises Invalid
    reference: Callable[[dict, int], float]  # instance, seed -> R (deterministic; may be costly)
    prepare: str = ""  # harness code run before the call: `args` (the arguments) and `hidden` are in scope
    hidden: tuple[str, ...] = field(default=())  # instance keys that only the harness's `prepare` may see
    provided: tuple[str, ...] = field(default=())  # arguments that `prepare` puts into `args` (not instance keys)

    def args(self, instance: dict) -> list:
        return [instance[a.name] for a in self.arguments if a.name not in self.provided]

    def payload(self, instance: dict) -> dict:
        """What the sandbox harness receives: the arguments and, for `prepare`, the hidden keys."""
        return {"args": self.args(instance), "hidden": {k: instance[k] for k in self.hidden}}


# ---------------------------------------------------------------------------------------------------------------
# Strict validity helpers (answers are JSON values)


def kind_of(x) -> str:
    return {bool: "a bool", int: "an int", float: "a float", str: "a string", list: "a list", dict: "a dict",
            type(None): "None"}.get(type(x), type(x).__name__)


def int_list(answer, what: str, length: int | None = None, lo: int | None = None, hi: int | None = None) -> list[int]:
    """`answer` as a list of ints (never bools or floats) within lo..hi, of the given length."""
    if type(answer) is not list:
        raise Invalid(f"{what} must be a list, not {kind_of(answer)}")
    if length is not None and len(answer) != length:
        raise Invalid(f"{what} has {len(answer)} entries, not {length}")
    for i, x in enumerate(answer):
        if type(x) is not int:
            raise Invalid(f"{what}[{i}] is {kind_of(x)}, not an int")
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            raise Invalid(f"{what}[{i}] = {x} is outside {lo}..{hi}")
    return answer


def index_set(answer, what: str, n: int, size: int | None = None) -> list[int]:
    """`answer` as a list of distinct indices into n things (exactly `size` of them if given)."""
    xs = int_list(answer, what, size, 0, n - 1)
    if len(set(xs)) != len(xs):
        raise Invalid(f"{what} repeats an index")
    return xs


def float_list(answer, what: str, length: int, lo: float, hi: float) -> list[float]:
    """`answer` as a list of finite numbers (ints or floats, never bools) within [lo, hi]."""
    if type(answer) is not list:
        raise Invalid(f"{what} must be a list, not {kind_of(answer)}")
    if len(answer) != length:
        raise Invalid(f"{what} has {len(answer)} entries, not {length}")
    out = []
    for i, x in enumerate(answer):
        if type(x) not in (int, float):
            raise Invalid(f"{what}[{i}] is {kind_of(x)}, not a number")
        if not lo <= x <= hi:  # exact for an int of any size; false for NaN and infinities
            raise Invalid(f"{what}[{i}] = {str(x)[:40]} is not a finite number in [{lo}, {hi}]")
        out.append(float(x))
    return out


def plain(answer):
    """A host-side return value as the JSON value the scorer sees (NumPy arrays and scalars as lists and numbers,
    tuples as lists), exactly as the sandbox harness converts it."""
    import numpy

    def convert(o):
        if isinstance(o, (numpy.ndarray, numpy.generic)):
            return o.tolist()
        raise TypeError(f"{type(o).__name__} is not a list, number or string")
    return json.loads(json.dumps(answer, default=convert))


# ---------------------------------------------------------------------------------------------------------------
# The score of a valid answer


def gap(fam: Family, value: float, r: float) -> float:
    """How much worse than the reference value R a value is: relative to |R| or absolute; negative when better."""
    excess = value - r if fam.sense == "min" else r - value
    return excess / abs(r) if fam.relative else excess


def score(fam: Family, value: float, t: float, r: float) -> float:
    """The score of a valid answer of objective `value` on an instance whose trivial answer has value t and whose
    reference value is r:

        1 - (1 - TRIVIAL_SCORE) * log(1 + g / eps) / log(1 + g_t / eps), at least FLOOR, and 1 for g <= 0,

    with g and g_t the gaps of the value and of t to r (`gap`) and eps the family's resolution. It is monotone in the
    value, TRIVIAL_SCORE at the trivial answer and 1 at the reference; eps sets where between them the map is steep
    (linear in the gap below eps, logarithmic above)."""
    gt = gap(fam, t, r)
    if not gt > 0:
        raise ValueError(f"{fam.name}: the trivial answer ({t}) is not worse than the reference ({r})")
    g = gap(fam, value, r)
    if g <= 0:
        return 1.0
    return max(FLOOR, 1 - (1 - TRIVIAL_SCORE) * math.log1p(g / fam.epsilon) / math.log1p(gt / fam.epsilon))


# ---------------------------------------------------------------------------------------------------------------
# Reference programs


def program_path(fam: Family, kind: str) -> Path:
    if kind not in KINDS:
        raise ValueError(f"unknown reference program {kind!r}")
    return PROGRAMS / fam.module / f"{kind}.py"


def program_text(fam: Family, kind: str) -> str:
    return program_path(fam, kind).read_text()


def host_call(fam: Family, kind: str, instance: dict, seed: int, effort: float | None = None):
    """Run one of the family's own reference programs on the host (trusted code, never a candidate's), as the harness
    would call it, and return its answer as the scorer sees it. `effort` replaces the program's EFFORT constant (the
    strong program's amount of search). The module is loaded afresh for every call."""
    path = program_path(fam, kind)
    spec = importlib.util.spec_from_file_location(f"evotaste_open_tasks_{fam.module}_{kind}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if effort is not None:
        if not hasattr(module, "EFFORT"):
            raise ValueError(f"{path} has no EFFORT constant")
        module.EFFORT = effort
    args = fam.args(instance)
    if fam.prepare:
        scope = {"args": args, "hidden": {k: instance[k] for k in fam.hidden}}
        exec(fam.prepare, scope)
        args = scope["args"]
    return plain(getattr(module, fam.function)(*args, seed))


def trivial_value(fam: Family, instance: dict, seed: int) -> float:
    """The anchor t: the objective value of the trivial program's answer (which must be valid)."""
    return fam.value(instance, host_call(fam, "trivial", instance, seed))


# ---------------------------------------------------------------------------------------------------------------
# The statement


def signature(fam: Family) -> str:
    args = ", ".join(f"{a.name}: {a.type}" for a in fam.arguments)
    return f"def {fam.function}({args}, seed: int) -> {fam.returns}:"


def statement(fam: Family, params: dict, instances: int, time_limit_s: float, memory_mb: int) -> str:
    """The problem as the model sees it, without the answer instruction: the function, the objective, the validity
    conditions, the hidden instances and how they are scored, the rules, and an example. It names no method."""
    args = "\n".join(f"- `{a.name}` ({a.type}): {a.text}" for a in fam.arguments)
    conditions = "\n".join(f"- {c}" for c in fam.validity)
    return f"""Write a Python function

    {signature(fam)}

{fam.task}

Arguments:
{args}
- `seed` (int): a seed, which your function may use.

Return {fam.answer}

An answer is valid when:
{conditions}

Your function is run on {instances} hidden instances. {fam.describe(params)} On each instance a valid answer scores between 0 and 1, higher {fam.better}, measured against reference solutions of that instance; an invalid answer, an error or running out of time scores 0. The score of your program is the average over the {instances} instances.

Rules:
- Each call may use {time_limit_s:g} seconds of CPU time, counted from the start of Python (starting Python and importing NumPy take about 0.1 s), and {memory_mb} MiB of memory.
- Your code cannot read the clock: the functions of the `time` module raise an error when your code calls them.
- The function must return the same answer whenever it is called with the same arguments. It may be run more than once on an instance, and if two runs return different answers, every instance scores 0. Before each call the global generators of `random` and `numpy.random` are seeded with `seed`.
- Python 3.12 with its standard library, NumPy and SciPy; no network. Anything your code prints is ignored.

Example: {fam.example}"""
