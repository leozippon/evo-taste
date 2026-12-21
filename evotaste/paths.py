"""Where the engine keeps what it makes and reads, from the environment: no path assumes a machine. scripts/env.sh sets
the variables for this machine, the platform's environment for its jobs. A root that is needed and not set is an
error, never a default.

    EVOTASTE_RUNS      the runs: <name>/ of every run (`prepare` makes a run there); commands take a run's name
    EVOTASTE_RESULTS   reports and the stages that read evaluations: <name>/ of every run
    EVOTASTE_LOGS      every command's log and the servers': <name>/ of every run
    EVOTASTE_MODELS    the model store: one directory per model, named as a run's config names its model
    EVOTASTE_HANDOFF   where adapters are handed to the server, on fast local storage
"""

from __future__ import annotations

import os
import re
from pathlib import Path

NAME = re.compile(r"^[A-Za-z0-9_-]+$")  # a run's or a member's name; '@' separates a member from a step


def _root(variable: str) -> Path:
    value = os.environ.get(variable)
    if not value:
        raise SystemExit(f"{variable} is not set: source scripts/env.sh, or the platform's environment, first")
    return Path(value)


def runs() -> Path:
    return _root("EVOTASTE_RUNS")


def run(name: str) -> Path:
    """The directory of the run `name`, always under the runs root: a command takes a run's name, never a path, so that
    no run lands in the code's directory (which a deploy replaces)."""
    if not NAME.match(name):
        raise SystemExit(f"{name!r} is not a run's name (letters, digits, '_' and '-'); a run is named, not located")
    return runs() / name


def results() -> Path:
    return _root("EVOTASTE_RESULTS")


def logs() -> Path:
    return _root("EVOTASTE_LOGS")


def handoff() -> Path:
    return _root("EVOTASTE_HANDOFF")


def model(name: str) -> Path:
    """The directory of the model a run's config names `name`: its weights and tokenizer. Nothing is ever fetched
    from a hub."""
    path = _root("EVOTASTE_MODELS") / name
    if not (path / "config.json").is_file():
        raise SystemExit(f"model {name!r} not found: {path} holds no config.json (EVOTASTE_MODELS is the model store, "
                         "one directory per model)")
    return path
