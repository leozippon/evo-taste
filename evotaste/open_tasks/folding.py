"""Lattice folding: lay a chain of H and P beads on the square grid, each bead on its own point and every bead next to
the one before, so that as many pairs of H beads as possible end up side by side (Dill's HP model in two dimensions).

Instances are random chains, each bead H with a probability set by the setting, as in the random sets of Unger and
Moult and of Hart and Istrail. The number of chains of n beads that avoid themselves grows like 2.64^n, so no table or
enumeration reaches the optimum at these lengths; no optimum is known, and the reference value is the strong program's
on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than
the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call

REFERENCE_EFFORT = 8
STEP = {"U": (0, 1), "D": (0, -1), "L": (-1, 0), "R": (1, 0)}


def value(instance: dict, answer) -> float:
    chain = instance["sequence"]
    n = len(chain)
    if type(answer) is not str:
        raise Invalid("the answer is not a string")
    if len(answer) != n - 1:
        raise Invalid(f"the answer has {len(answer)} moves, not {n - 1}")
    if set(answer) - set(STEP):
        raise Invalid("the answer holds a character other than U, D, L and R")
    x = y = 0
    at = {(0, 0): 0}
    for i, move in enumerate(answer, 1):
        dx, dy = STEP[move]
        x, y = x + dx, y + dy
        if (x, y) in at:
            raise Invalid(f"beads {at[x, y]} and {i} are on the same point")
        at[x, y] = i
    contacts = 0
    for (x, y), i in at.items():
        if chain[i] == "H":
            for p in ((x + 1, y), (x, y + 1)):
                j = at.get(p)
                if j is not None and chain[j] == "H" and abs(i - j) > 1:
                    contacts += 1
    return float(contacts)


SYMMETRIES = [str.maketrans("UDLR", image)  # the moves under the turns and mirrorings of the square
              for image in ("UDLR", "LRDU", "DURL", "RLUD", "UDRL", "DULR", "RLDU", "LRUD")]


def canonical(answer: str) -> str:
    """The fold up to the turns and mirrorings of the grid."""
    return min(answer.translate(t) for t in SYMMETRIES) if answer else answer


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    return {"sequence": "".join("H" if rng.random() < p["h"] else "P" for _ in range(p["n"]))}


def describe(p: dict) -> str:
    return f"Each is a chain of {p['n']} beads, each H with probability {p['h']} and P otherwise."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "n50-h40": {"n": 50, "h": 0.4},
    "n55-h45": {"n": 55, "h": 0.45},
    "n60-h50": {"n": 60, "h": 0.5},
    "n70-h45": {"n": 70, "h": 0.45},
    "n80-h40": {"n": 80, "h": 0.4},
    "n90-h50": {"n": 90, "h": 0.5},
    "n100-h45": {"n": 100, "h": 0.45},
    "n110-h50": {"n": 110, "h": 0.5},
}

FAMILY = Family(
    name="lattice-folding", module="folding", function="fold",
    arguments=(Argument("sequence", "str", "the chain, a string of the letters H and P, one per bead"),),
    returns="str",
    task="The function lays the beads of the chain on the points of the square grid with integer coordinates: bead 0 "
         "on (0, 0), and each next bead one step up, down, left or right from the one before. No two beads may share "
         "a point. A contact is a pair of H beads on neighbouring points (one step apart) that are not next to each "
         "other in the chain. The more contacts, the better.",
    answer="the moves as a string of len(sequence) - 1 letters: letter i (counting from 0) takes bead i to bead "
           "i + 1, U adding 1 to y, D taking 1 from y, R adding 1 to x and L taking 1 from x.",
    validity=("the answer is a string of len(sequence) - 1 letters, each U, D, L or R;",
              "no two beads are on the same point."),
    better="for more contacts",
    example="`fold(\"HPPH\", 0)` could return `\"RUL\"`: the beads are on (0, 0), (1, 0), (1, 1) and (0, 1), and "
            "beads 0 and 3, both H, are neighbours, so there is 1 contact. `\"RRR\"` would have none; `\"RLR\"` would "
            "put bead 2 on bead 0's point.",
    sense="max", relative=True, epsilon=1.0, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
