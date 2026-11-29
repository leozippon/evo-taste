"""Open tasks (docs/dev/OPEN_TASKS_SPEC.md; notes in docs/dev/OPEN_TASKS_NOTES.md): problems that ask for a program
and have no single correct answer. A program is run in the sandbox on hidden instances and scored by the quality of
what it returns.

    family(name) -> Family     an open family (core.Family); a held-back family is refused (HeldBack)
    open_families()            the names of the open families

The families and their split into open and held-back families are fixed in configs/open-tasks-split.yaml by a seeded
draw; `split()` checks that the file records exactly that draw. Only open families have code, and every entry point
(the census, the self-test) reaches a family through `family`, so nothing can be run on a held-back one.
"""

from __future__ import annotations

import functools
import importlib
import random
from pathlib import Path

import yaml

from evotaste.tasks import stable_seed

SPLIT_FILE = Path(__file__).resolve().parents[2] / "configs" / "open-tasks-split.yaml"
MODULES = {"bin-packing": "binpacking", "blackbox": "blackbox", "knapsack": "knapsack", "makespan": "makespan",
           "max-cut": "maxcut", "p-median": "pmedian", "set-cover": "setcover", "steiner-tree": "steiner"}


class HeldBack(Exception):
    """A held-back family: nothing may be run on it."""


def draw(names, seed: int, held: int) -> list[str]:
    """The held-back families of the split: a seeded sample of the sorted names."""
    return sorted(random.Random(stable_seed("open-tasks-split", seed)).sample(sorted(names), held))


@functools.cache
def split() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(open, held back) as recorded in the split file, refused unless the record is the seeded draw itself."""
    s = yaml.safe_load(SPLIT_FILE.read_text())
    held = draw(s["families"], s["seed"], s["held"])
    opened = sorted(set(s["families"]) - set(held))
    if s["held_back"] != held or s["open"] != opened:
        raise RuntimeError(f"{SPLIT_FILE}: the recorded split is not the seeded draw ({held} held back)")
    if sorted(MODULES) != opened:
        raise RuntimeError(f"open families with code {sorted(MODULES)} are not the open families {opened}")
    return tuple(opened), tuple(held)


def open_families() -> tuple[str, ...]:
    return split()[0]


def family(name: str):
    """The open family `name` (core.Family). Refuses a held-back family and an unknown name."""
    opened, held = split()
    if name in held:
        raise HeldBack(f"{name} is a held-back family (configs/open-tasks-split.yaml): nothing may be run on it")
    if name not in opened:
        raise KeyError(f"unknown open-task family {name!r}; the open families are {', '.join(opened)}")
    return importlib.import_module(f"evotaste.open_tasks.{MODULES[name]}").FAMILY
