"""Shortest common supersequence: a string that contains each of the given strings as a subsequence, as short as
possible.

Instances are uniform random strings over an alphabet of 4 letters, as in the random sets of Fraser and of Blum,
Cotta, Fernandez and Gallardo, five strings or more: for k strings of length L a table over all tuples of positions has
(L + 1)^k cells, which for four strings of 80 letters a program fills within the time limit. No optimum is known; the
reference value is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the
candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, kind_of

REFERENCE_EFFORT = 8
ALPHABETS = {4: "ACGT"}


def value(instance: dict, answer) -> float:
    strings = instance["strings"]
    if type(answer) is not str:
        raise Invalid(f"the answer must be a string, not {kind_of(answer)}")
    total = sum(map(len, strings))
    if len(answer) > total:
        raise Invalid(f"the answer has length {len(answer)}, more than the {total} letters of all strings together")
    for i, s in enumerate(strings):
        k = 0
        for letter in answer:
            if k < len(s) and letter == s[k]:
                k += 1
        if k < len(s):
            raise Invalid(f"strings[{i}] is not a subsequence of the answer: its letters from position {k} on are "
                          f"missing")
    return float(len(answer))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    alphabet = ALPHABETS[p["letters"]]
    return {"strings": ["".join(rng.choice(alphabet) for _ in range(p["length"])) for _ in range(p["n"])]}


def describe(p: dict) -> str:
    return (f"Each has {p['n']} strings of length {p['length']} over the alphabet \"{ALPHABETS[p['letters']]}\", every "
            f"letter drawn uniformly from the alphabet.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # over 8 or 20 letters majority merge stays 27 to 41% above the reference and scores 0.4 to 0.6; over 2
    # letters with 5 strings or more it comes within 6% and scores above 0.8
    "n5-l100-a4": {"n": 5, "length": 100, "letters": 4},
    "n6-l80-a4": {"n": 6, "length": 80, "letters": 4},
    "n7-l70-a4": {"n": 7, "length": 70, "letters": 4},
    "n8-l60-a4": {"n": 8, "length": 60, "letters": 4},
    "n8-l80-a4": {"n": 8, "length": 80, "letters": 4},
    "n10-l50-a4": {"n": 10, "length": 50, "letters": 4},
    "n10-l80-a4": {"n": 10, "length": 80, "letters": 4},
    "n15-l50-a4": {"n": 15, "length": 50, "letters": 4},
}

FAMILY = Family(
    name="common-supersequence", module="supersequence", function="merge",
    arguments=(Argument("strings", "list[str]", "the strings, of equal length"),),
    returns="str",
    task="The function finds a string that contains each of the given strings as a subsequence: the letters of each "
         "given string appear in it in the same order, not necessarily next to each other. The shorter it is, the "
         "better.",
    answer="a string (str) that has every string of `strings` as a subsequence.",
    validity=("the answer is a string (str) of at most sum(len(s) for s in strings) characters;",
              "for every s in `strings`, the letters of s appear in the answer in the order of s: the answer is s with "
              "letters inserted."),
    better="for a shorter string",
    example='`merge(["ACG", "CAG", "GAC"], 0)` could return `"GACAG"`: "ACG" is its letters 2, 3 and 5 (counting from '
            '1), "CAG" its letters 3, 4 and 5, and "GAC" its first three letters; its length is 5.',
    sense="min", relative=True, epsilon=0.02, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
