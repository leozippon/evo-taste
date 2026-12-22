"""Open tasks: problems that ask for a program and have no single correct answer. A program is run in the sandbox on
hidden instances and scored by the quality of what it returns (docs/design/open-tasks.md; docs/dev/OPEN_TASKS_NOTES.md).

    roles()               family -> "training" | "selection" | "blind", for every family the roles file gives one
    unassigned()          the registered families without a role
    family(name)          a registered family (core.Family); a blind family is refused (Blind)
    module(name)          its module (a training family's also has `draw`, a setting from its ranges)
    families(role=None)   the families of a role, or of training and selection together
    draw_pool()           the families the roles file's draw assigns; drawn(seed, candidates) the draw itself
    unseal(seal)          lets this process reach the blind families: with a blind evaluation's receipt for
                          everything, with REFERENCES for their own reference programs only
    candidates(names)     refuses to run a candidate program on a blind family without such a receipt

Every family's role comes from one committed file, ROLES_FILE: the training families, the selection families, and the
seeded draw that gives the families written in December their roles once a usability gate has passed them (its command
is evotaste.open_tasks.draw); `roles` refuses to answer unless the file records exactly that draw. A registered family
without a role (one of the draw's before it is recorded, or one that failed the gate) is reached by name and listed
nowhere. Training families feed the training stream and the fixed problems, selection families the fixed problems only.
Nothing is generated, built, loaded or scored for a blind family: every entry point reaches a family through `family`,
`module` or `families`, which refuse one. There are two exceptions, each a seal a process takes off for itself. The
blind evaluation of a harvest (evotaste.harvest): once its guard has found the committed manifest in order and written
the opening to the ledger, it unseals its own process with the receipt, and so do the instruments that later read that
evaluation's attempts. And the self-test (open_tasks.selftest --blind), which unseals with REFERENCES: it may build a
blind family's problems and run the family's own reference programs on them (harness.references), and everything that
runs a candidate program (harness.evaluate, the phase instrument) still refuses it.

A family is one module exposing FAMILY, with its reference programs under programs/<module>/; MODULES registers it,
and the roles file names it.
"""

from __future__ import annotations

import functools
import importlib
import random
from dataclasses import dataclass
from pathlib import Path

import yaml

from evotaste.seeds import stable_seed

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
ROLES_FILE = CONFIGS / "family-roles.yaml"
MODULES = {  # every family, by its name: its module
    "bandwidth": "bandwidth", "bin-packing": "binpacking", "blackbox": "blackbox", "circle-packing": "circles",
    "closest-string": "closeststring", "colouring": "colouring", "common-supersequence": "supersequence",
    "communication-tree": "communication", "congested-routing": "routing", "cvrp": "cvrp",
    "facility-location": "facility", "feedback-vertex-set": "feedback", "fixed-charge-transport": "transport",
    "flow-shop": "flowshop", "generalised-assignment": "assignment", "graph-drawing": "drawing",
    "graph-partition": "partition", "independent-set": "independentset", "job-shop": "jobshop", "knapsack": "knapsack",
    "latin-square-completion": "latin", "layered-crossing": "crossing", "linear-ordering": "linearordering",
    "low-autocorrelation": "autocorrelation", "makespan": "makespan", "max-cut": "maxcut", "max-sat": "maxsat",
    "maximum-parsimony": "parsimony", "orienteering": "orienteering", "p-median": "pmedian",
    "pairwise-coverage": "pairwise", "project-scheduling": "project", "quadratic-assignment": "qap",
    "range-assignment": "ranges", "sequence-alignment": "alignment", "set-cover": "setcover", "steiner-tree": "steiner",
    "strip-packing": "strippacking", "target-set-selection": "targets", "three-index-assignment": "triples",
    "tsp": "tsp", "weighted-tardiness": "tardiness",
}
DRAWN = ("gate", "failed", "candidates", "blind", "selection")  # what the draw command adds to the roles file's draw


class Blind(Exception):
    """A blind family: nothing may be run on it."""


# Every opening of the blind families is a row of this table of the ledger (evotaste.harvest writes them); relative
# to the repository root, where every command runs.
LEDGER = Path("docs/blind-ledger.md")
LEDGER_COLUMNS = "| time | run | revision | manifest sha256 | adapters | samples | shard | blind families |"


@dataclass(frozen=True)
class Receipt:
    """What harvest.blind_guard issues for one opening of the blind families: the line it wrote to the ledger."""
    line: str


def openings() -> list[str]:
    """The rows of the ledger's table of openings, as written."""
    if not LEDGER.exists() or LEDGER_COLUMNS not in LEDGER.read_text():
        return []
    rows = LEDGER.read_text().split(LEDGER_COLUMNS, 1)[1].splitlines()
    return [row.strip() for row in rows if row.startswith("|") and not set(row) <= set("|- ")]


REFERENCES = "references"  # the self-test's seal: a blind family's code and its own reference programs, no candidate
_UNSEALED: Receipt | str | None = None


def unseal(seal) -> None:
    """Let this process reach the registered blind families, in its own process and, handed on, in the processes that
    build problems for it. With a blind evaluation's receipt (harvest.blind_guard, harvest.blind_receipt), which
    must be a row of the ledger, candidate programs may be run on them; with REFERENCES only the families' own
    reference programs (`candidates`)."""
    global _UNSEALED
    if seal != REFERENCES and not (isinstance(seal, Receipt) and seal.line.strip() in openings()):
        raise Blind(f"the blind families open only with a blind evaluation's receipt, a row of {LEDGER}, or for "
                    "their own reference programs")
    if not isinstance(_UNSEALED, Receipt):  # a receipt is not traded for less
        _UNSEALED = seal


def inherit(roles_file: Path, seal) -> None:
    """In a process that builds problems for another (problems.builders): the other's roles file, and its seal if it
    has one (`unseal`)."""
    global ROLES_FILE
    ROLES_FILE = roles_file
    roles.cache_clear()
    if seal is not None:
        unseal(seal)


def candidates(names) -> None:
    """Refuse to run a candidate program (anything but a family's own reference programs) on a blind family unless
    this process holds a blind evaluation's receipt."""
    blind = sorted({n for n in names if roles().get(n) == "blind"})
    if blind and not isinstance(_UNSEALED, Receipt):
        raise Blind(f"{', '.join(blind)}: no candidate program runs on a blind family without a blind evaluation's "
                    "receipt")


def drawn(seed: int, candidates) -> dict[str, list[str]]:
    """The draw of the roles file: one sample of the candidates' sorted names, seeded by stable_seed("family-roles",
    seed), orders them; the first round(2n/3) are blind and the rest selection."""
    order = random.Random(stable_seed("family-roles", seed)).sample(sorted(candidates), len(candidates))
    k = round(2 * len(order) / 3)
    return {"blind": sorted(order[:k]), "selection": sorted(order[k:])}


def _roles_file() -> dict:
    return yaml.safe_load(ROLES_FILE.read_text())


@functools.cache
def roles() -> dict[str, str]:
    """family -> role, from ROLES_FILE: its training and selection families (less those of its selection that failed
    the gate) and, once the draw is recorded, the draw's blind and selection families. Refused: a recorded draw that
    is not the seeded draw of the draw's families that passed the gate, a family named twice or not registered, and a
    registered family the file does not name."""
    data = _roles_file()
    draw = data["draw"]
    if "candidates" not in draw and sorted(draw) != ["families", "seed"]:
        raise RuntimeError(f"{ROLES_FILE}: the draw holds its seed and families until it is recorded, all of "
                           f"{list(DRAWN)} after")
    lists = [("training", data["training"])]
    if "candidates" in draw:
        failed = set(draw.get("failed", ()))
        if (sorted(draw) != sorted(("seed", "families", *DRAWN))
                or not failed <= set(draw["families"]) | set(data["selection"])
                or draw["candidates"] != sorted(set(draw["families"]) - failed)
                or {k: draw[k] for k in ("blind", "selection")} != drawn(draw["seed"], draw["candidates"])):
            raise RuntimeError(f"{ROLES_FILE}: the recorded draw is not the seeded draw of the families that passed "
                               "the gate")
        lists += [("selection", [n for n in data["selection"] if n not in failed]), ("blind", draw["blind"]),
                  ("selection", draw["selection"])]
    else:
        lists += [("selection", data["selection"])]
    out: dict[str, str] = {}
    for role, names in lists:
        for name in names:
            if name in out:
                raise RuntimeError(f"{ROLES_FILE}: {name} has two roles")
            out[name] = role
    named = set(data["training"]) | set(data["selection"]) | set(draw["families"])
    if named - set(MODULES) or set(MODULES) - named:
        raise RuntimeError(f"{ROLES_FILE}: it names families that are not registered "
                           f"({sorted(named - set(MODULES))}), or leaves registered ones out "
                           f"({sorted(set(MODULES) - named)})")
    return out


def unassigned() -> list[str]:
    """The registered families without a role: reached by name, listed nowhere."""
    return sorted(set(MODULES) - set(roles()))


def draw_pool() -> list[str]:
    """The families the roles file's draw assigns: those written in December."""
    return sorted(_roles_file()["draw"]["families"])


def module(name: str):
    """The module of the registered or unassigned family `name`. Refuses a blind family (unless the process is
    unsealed) and an unknown name."""
    if roles().get(name) == "blind" and _UNSEALED is None:
        raise Blind(f"{name} is a blind family ({ROLES_FILE.name}): nothing may be run on it")
    found = MODULES.get(name)
    if found is None:
        raise KeyError(f"unknown open-task family {name!r}; the registered families are {', '.join(families())}")
    return importlib.import_module(f"evotaste.open_tasks.{found}")


def family(name: str):
    """The registered family `name` (core.Family), with the refusals of `module`."""
    return module(name).FAMILY


def families(role: str | None = None) -> list[str]:
    """The families of `role`, or of training and selection together. The blind ones are listed only to an unsealed
    process, and only when asked for by role."""
    if role not in (None, "training", "selection", "blind"):
        raise ValueError(f"unknown role {role!r}")
    if role == "blind" and _UNSEALED is None:
        raise Blind("the blind families are not listed: nothing may be run on them")
    return sorted(n for n, r in roles().items() if r == role or (role is None and r != "blind"))
