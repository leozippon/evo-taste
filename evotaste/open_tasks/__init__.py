"""Open tasks: problems that ask for a program and have no single correct answer. A program is run in the sandbox on
hidden instances and scored by the quality of what it returns (docs/design/open-tasks.md; docs/dev/OPEN_TASKS_NOTES.md).

    roles()               family -> "training" | "selection" | "blind", for every family of the committed draws
    family(name)          a registered family (core.Family); a blind family is refused (Blind)
    module(name)          its module (a training family's also has `draw`, a setting from its ranges)
    families(role=None)   the registered families of a role, or of training and selection together
    unseal(seal)          lets this process reach the blind families: with a blind evaluation's receipt for
                          everything, with REFERENCES for their own reference programs only
    candidates(names)     refuses to run a candidate program on a blind family without such a receipt

Every family's role comes from three committed draw files, each made by a seeded draw before the code of its families
existed and never edited; `roles` composes them and refuses to answer unless each file records exactly its draw.
Training families feed the training stream and the fixed problems, selection families the fixed problems only. Nothing
is generated, built, loaded or scored for a blind family: every entry point reaches a family through `family`,
`module` or `families`, which refuse one. There are two exceptions, each a seal a process takes off for itself.
The blind evaluation of a harvest (evotaste.harvest): once its guard has found the committed manifest in order and
written the opening to the ledger, it unseals its own process with the receipt, and so do the instruments that later
read that evaluation's attempts. And the self-test (open_tasks.selftest --blind), which unseals with REFERENCES: it
may build a blind family's problems and run the family's own reference programs on them (harness.references), and
everything that runs a candidate program (harness.evaluate, the phase instrument) still refuses it.

A family is one module exposing FAMILY, with its reference programs under programs/<module>/; MODULES registers it,
or UNASSIGNED holds it, reachable by name but listed nowhere, until a draw gives it a role.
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
SPLIT_FILE = CONFIGS / "open-tasks-split.yaml"  # twelve families: four held back (blind), eight open
ROLES_FILE = CONFIGS / "open-tasks-roles.yaml"  # the eight open ones: three selection, five training
ROLES_2_FILE = CONFIGS / "open-tasks-roles-2.yaml"  # twelve further ones: two blind, three selection, seven training
MODULES = {  # every family of the three draws, by role
    # training
    "bandwidth": "bandwidth", "bin-packing": "binpacking", "flow-shop": "flowshop",
    "generalised-assignment": "assignment", "graph-partition": "partition", "independent-set": "independentset",
    "makespan": "makespan", "max-sat": "maxsat", "p-median": "pmedian", "quadratic-assignment": "qap",
    "set-cover": "setcover", "steiner-tree": "steiner",
    # selection
    "blackbox": "blackbox", "facility-location": "facility", "job-shop": "jobshop", "knapsack": "knapsack",
    "linear-ordering": "linearordering", "max-cut": "maxcut",
    # blind
    "closest-string": "closeststring", "colouring": "colouring", "cvrp": "cvrp", "strip-packing": "strippacking",
    "tsp": "tsp", "weighted-tardiness": "tardiness",
}
# Families written after the last draw, held without a role until a usability gate and a seeded draw assign them (then
# they move to MODULES with their draw file). They are reached by name only: `families` never lists them, so no run
# trains, probes, selects or evaluates on them, and the self-test runs them when named (--families).
UNASSIGNED = {"orienteering": "orienteering", "project-scheduling": "project",
              "common-supersequence": "supersequence", "layered-crossing": "crossing",
              "circle-packing": "circles", "fixed-charge-transport": "transport",
              "boolean-factorisation": "factorisation", "feedback-vertex-set": "feedback",
              "congested-routing": "routing", "latin-square-completion": "latin", "range-assignment": "ranges",
              "three-index-assignment": "triples", "communication-tree": "communication",
              "sequence-alignment": "alignment", "lattice-folding": "folding", "graph-drawing": "drawing",
              "maximum-parsimony": "parsimony", "target-set-selection": "targets",
              "pairwise-coverage": "pairwise", "low-autocorrelation": "autocorrelation"}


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


def candidates(names) -> None:
    """Refuse to run a candidate program (anything but a family's own reference programs) on a blind family unless
    this process holds a blind evaluation's receipt."""
    blind = sorted({n for n in names if roles().get(n) == "blind"})
    if blind and not isinstance(_UNSEALED, Receipt):
        raise Blind(f"{', '.join(blind)}: no candidate program runs on a blind family without a blind evaluation's "
                    "receipt")


def _sample(key: str, seed: int, names, k: int) -> list[str]:
    return random.Random(stable_seed(key, seed)).sample(sorted(names), k)


@functools.cache
def roles() -> dict[str, str]:
    """family -> role, from the three draw files, each refused unless it records exactly its seeded draw (stated in
    its header)."""
    def load(path: Path, drawn) -> dict:  # drawn(recorded): what the file must record under which keys
        recorded = yaml.safe_load(path.read_text())
        wrong = [k for k, v in drawn(recorded).items() if recorded[k] != v]
        if wrong:
            raise RuntimeError(f"{path}: the recorded {', '.join(wrong)} are not the seeded draw")
        return recorded

    def split(s):
        held = sorted(_sample("open-tasks-split", s["seed"], s["families"], s["held"]))
        return {"held_back": held, "open": sorted(set(s["families"]) - set(held))}

    first = load(SPLIT_FILE, split)

    def open_roles(r):
        selection = sorted(_sample("open-tasks-roles", r["seed"], first["open"], r["selection_count"]))
        return {"selection": selection, "training": sorted(set(first["open"]) - set(selection))}

    second = load(ROLES_FILE, open_roles)

    def further(r):
        order = _sample("open-tasks-roles-2", r["seed"], r["families"], len(r["families"]))
        return {"blind": sorted(order[:2]), "selection": sorted(order[2:5]), "training": sorted(order[5:])}

    third = load(ROLES_2_FILE, further)
    out: dict[str, str] = {}
    for role, names in (("blind", first["held_back"]), ("selection", second["selection"]),
                        ("training", second["training"]), ("blind", third["blind"]),
                        ("selection", third["selection"]), ("training", third["training"])):
        for name in names:
            if name in out:
                raise RuntimeError(f"{name} has a role in two draw files")
            out[name] = role
    stray = sorted(set(MODULES) - set(out))
    if stray:
        raise RuntimeError(f"registered families without a drawn role: {stray}")
    return out


def module(name: str):
    """The module of the registered or unassigned family `name`. Refuses a blind family (unless the process is
    unsealed) and an unknown name."""
    if roles().get(name) == "blind" and _UNSEALED is None:
        raise Blind(f"{name} is a blind family ({SPLIT_FILE.name}, {ROLES_2_FILE.name}): nothing may be run on it")
    found = MODULES.get(name) or UNASSIGNED.get(name)
    if found is None:
        raise KeyError(f"unknown open-task family {name!r}; the registered families are {', '.join(families())}")
    return importlib.import_module(f"evotaste.open_tasks.{found}")


def family(name: str):
    """The registered family `name` (core.Family), with the refusals of `module`."""
    return module(name).FAMILY


def families(role: str | None = None) -> list[str]:
    """The registered families of `role`, or of training and selection together. The blind ones are listed only to
    an unsealed process, and only when asked for by role."""
    if role not in (None, "training", "selection", "blind"):
        raise ValueError(f"unknown role {role!r}")
    if role == "blind" and _UNSEALED is None:
        raise Blind("the blind families are not listed: nothing may be run on them")
    return sorted(n for n in MODULES if roles()[n] == role or (role is None and roles()[n] != "blind"))
