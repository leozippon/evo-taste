"""Sequence alignment: write related DNA sequences one under another, with gaps, so that the columns agree as much as
possible, counted over every pair of sequences (the sum-of-pairs cost).

Instances in the manner of the simulated sets of Rosetta and of BAliBASE's simulations: a random root sequence over
A, C, G and T, copied down a random binary tree with random substitutions and short insertions and deletions on every
branch; the leaves are the sequences, in random order. A pair of letters in a column costs 1 if they differ, a letter
against a gap costs GAP, and two gaps cost nothing. The cost of an alignment of k sequences of length L by a table over
all their positions is L^k, out of reach for six sequences and more; no optimum is known, and the reference value is
the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so
it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, list_of

REFERENCE_EFFORT = 8
GAP = 2
LETTERS = "ACGT"


def value(instance: dict, answer) -> float:
    sequences = instance["sequences"]
    rows = list_of(answer, "the answer", len(sequences))
    for i, row in enumerate(rows):
        if type(row) is not str:
            raise Invalid(f"the answer[{i}] is not a string")
        if set(row) - set(LETTERS + "-"):
            raise Invalid(f"the answer[{i}] holds a character other than A, C, G, T and -")
        if row.replace("-", "") != sequences[i]:
            raise Invalid(f"the answer[{i}] without its gaps is not sequence {i}")
    if len({len(row) for row in rows}) != 1:
        raise Invalid("the rows of the answer are not all of the same length")
    cost = 0
    for column in zip(*rows):
        counts = [column.count(x) for x in LETTERS]
        letters = sum(counts)
        cost += (letters * letters - sum(c * c for c in counts)) // 2 + GAP * letters * (len(column) - letters)
    return float(cost)


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)

    def mutate(s: str) -> str:
        out = []
        for x in s:
            if rng.random() < p["indel"] / 2:  # this letter deleted
                continue
            out.append(rng.choice(LETTERS) if rng.random() < p["change"] else x)
            if rng.random() < p["indel"] / 2:  # an insertion of 1 to 3 random letters
                out.extend(rng.choice(LETTERS) for _ in range(rng.randint(1, 3)))
        return "".join(out)

    pool = ["".join(rng.choice(LETTERS) for _ in range(p["length"]))]
    while len(pool) < p["k"]:
        parent = pool.pop(rng.randrange(len(pool)))
        pool += [mutate(parent), mutate(parent)]
    rng.shuffle(pool)
    return {"sequences": pool}


def describe(p: dict) -> str:
    return (f"Each has {p['k']} sequences over A, C, G and T, copied from one random sequence of {p['length']} letters "
            f"down a random binary tree: from each parent to each child, each letter changes to a random letter with "
            f"probability {p['change']}, and deletions of a letter and insertions of 1 to 3 random letters each "
            f"happen with probability {p['indel'] / 2} per letter. The sequences come in random order.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # with more change per branch the sequences grow too unlike to align; with six, the search settles
    "k8-l80-c04-i03": {"k": 8, "length": 80, "change": 0.04, "indel": 0.03},
    "k10-l120-c04-i03": {"k": 10, "length": 120, "change": 0.04, "indel": 0.03},
    "k10-l100-c05-i02": {"k": 10, "length": 100, "change": 0.05, "indel": 0.02},
    "k12-l80-c04-i03": {"k": 12, "length": 80, "change": 0.04, "indel": 0.03},
    "k12-l100-c05-i02": {"k": 12, "length": 100, "change": 0.05, "indel": 0.02},
    "k12-l120-c03-i02": {"k": 12, "length": 120, "change": 0.03, "indel": 0.02},
    "k16-l80-c05-i02": {"k": 16, "length": 80, "change": 0.05, "indel": 0.02},
    "k16-l100-c03-i03": {"k": 16, "length": 100, "change": 0.03, "indel": 0.03},
}

FAMILY = Family(
    name="sequence-alignment", module="alignment", function="align",
    arguments=(Argument("sequences", "list[str]", "the sequences, strings over the letters A, C, G and T"),),
    returns="list[str]",
    task="The function writes the sequences one under another, inserting gaps (the character -) into them, so that "
         "all rows have the same length. In every column, each pair of rows costs: 0 for two equal letters, 1 for "
         "two different letters, 2 for a letter against a gap, and 0 for two gaps. The smaller the total cost over "
         "all columns and all pairs of rows, the better.",
    answer="a list of strings, one row per sequence, in the order of `sequences`: row i is sequence i with gaps "
           "inserted anywhere.",
    validity=("the answer is a list of len(sequences) strings of the characters A, C, G, T and -;",
              "row i with its gaps removed is sequence i;",
              "all rows have the same length."),
    better="for a smaller total cost",
    example="`align([\"ACGT\", \"AGT\", \"ACT\"], 0)` could return `[\"ACGT\", \"A-GT\", \"AC-T\"]`: column 2 costs "
            "2 (C against a gap) + 0 (C, C) + 2 (a gap against C) = 4, column 3 costs 0 + 2 + 2 = 4, the other "
            "columns 0, so the cost is 8. `[\"ACGT\", \"AGT-\", \"AC-T\"]` would cost 0 + 2 + 5 + 4 = 11; "
            "`[\"ACGT\", \"AGT\", \"ACT\"]` would have rows of different lengths.",
    sense="min", relative=True, epsilon=0.01, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
