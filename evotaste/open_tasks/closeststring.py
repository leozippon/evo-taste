"""Closest string: a string of given length whose largest Hamming distance to any of the given strings is least.

Instances are uniform random strings over an alphabet of 4 or 20 letters. No optimum is known; the reference value is
the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so
it is never worse than the strong program itself; on development instances it was within 2 of the linear-programming
lower bound). Strings descended from a few random ancestors (groups of unequal
size, each letter mutated with probability 0.3 to 0.5) were tried and left out: the consensus string follows the
largest group and scores about as low as the trivial answer there.
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, kind_of

REFERENCE_EFFORT = 8
ALPHABETS = {4: "ACGT", 20: "ACDEFGHIKLMNPQRSTVWY"}


def value(instance: dict, answer) -> float:
    strings, alphabet = instance["strings"], instance["alphabet"]
    length = len(strings[0])
    if type(answer) is not str:
        raise Invalid(f"the answer must be a string, not {kind_of(answer)}")
    if len(answer) != length:
        raise Invalid(f"the answer has length {len(answer)}, not {length}")
    stray = set(answer) - set(alphabet)
    if stray:
        raise Invalid(f"the answer uses {sorted(stray)[0]!r}, which is not in the alphabet")
    return float(max(sum(a != b for a, b in zip(answer, s)) for s in strings))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    alphabet = ALPHABETS[p["letters"]]
    return {"strings": ["".join(rng.choice(alphabet) for _ in range(p["length"])) for _ in range(p["n"])],
            "alphabet": alphabet}


def describe(p: dict) -> str:
    return (f"Each has {p['n']} strings of length {p['length']} over the alphabet \"{ALPHABETS[p['letters']]}\", every "
            f"letter drawn uniformly from the alphabet.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def draw(rng: random.Random) -> dict:
    """A setting for the generated training stream: around the fixed settings and wider (never one of them)."""
    while True:
        letters = rng.choice([4, 20])
        n = rng.randint(8, 20 if letters == 4 else 30)
        p = {"n": n, "length": rng.randint(max(200, 12 * n), 600), "letters": letters}
        if p not in SETTINGS.values():
            return p


# Strings at least 12 times as long as they are many; over 4 letters at most 20 of them, over 20 letters at most 30.
# With fewer letters, or with more strings for their length, the farthest string stays far from any string, the
# consensus included: over two letters, or with 30 strings of length 200, the consensus scores 0.5 to 0.6, and from one
# instance to the next 0.4 to 0.8; with 25 to 29 strings over 4 letters, 0.6 to 0.68.
SETTINGS = {
    "n8-l200-a4": {"n": 8, "length": 200, "letters": 4},
    "n10-l300-a20": {"n": 10, "length": 300, "letters": 20},
    "n12-l400-a4": {"n": 12, "length": 400, "letters": 4},
    "n15-l250-a20": {"n": 15, "length": 250, "letters": 20},
    "n20-l300-a4": {"n": 20, "length": 300, "letters": 4},
    "n20-l500-a20": {"n": 20, "length": 500, "letters": 20},
    "n16-l500-a4": {"n": 16, "length": 500, "letters": 4},
    "n30-l600-a20": {"n": 30, "length": 600, "letters": 20},
}

FAMILY = Family(
    name="closest-string", module="closeststring", function="closest",
    arguments=(Argument("strings", "list[str]", "the strings, all of the same length, over the alphabet"),
               Argument("alphabet", "str", "the letters the strings are made of, each once")),
    returns="str",
    task="The function finds a string of the same length as the given strings, over the same alphabet. Its distance "
         "to a given string is the number of positions at which the two differ; the smaller its largest distance "
         "to any of the given strings, the better.",
    answer="a string of len(strings[0]) letters, each from `alphabet`.",
    validity=("the answer is a string (str) of length len(strings[0]);",
              "every letter of it is in `alphabet`."),
    better="for a smaller largest distance",
    example='`closest(["ACGT", "AGGA", "TCGA"], "ACGT", 0)` could return `"ACGG"`: it differs from "ACGT" at one '
            'position, from "AGGA" at two and from "TCGA" at two, so its largest distance is 2.',
    sense="min", relative=True, epsilon=0.04, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
