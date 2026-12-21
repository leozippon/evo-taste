"""Maximum parsimony: join DNA sequences into a binary tree that explains them with as few letter changes as possible,
the inner nodes' sequences being free (the small parsimony problem of each tree, solved by Fitch's algorithm).

Instances in the manner of simulated phylogenetic data: a random root sequence over A, C, G and T, copied down a random
binary tree (each lineage split in two at random until there are n) with every letter changing to another random letter
with a probability drawn for each branch; the leaves are the sequences, in random order. The number of trees is
(2n - 5)!!, and exact searches by branch and bound end in reasonable time only for about twenty sequences or fewer,
far fewer than these; no optimum is known, and the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the strong
program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, kind_of

REFERENCE_EFFORT = 8
LETTERS = "ACGT"


def leaves(answer, n: int) -> list[int]:
    """The indices at the leaves of a tree written as nested pairs, each checked, in no particular order."""
    stack, found = [(answer, "the answer")], []
    while stack:
        node, what = stack.pop()
        if type(node) is int:
            if not 0 <= node < n:
                raise Invalid(f"{what} = {node} is outside 0..{n - 1}")
            found.append(node)
        elif type(node) is list:
            if len(node) != 2:
                raise Invalid(f"{what} has {len(node)} entries, not 2")
            stack += [(node[1], f"{what}[1]"), (node[0], f"{what}[0]")]
        else:
            raise Invalid(f"{what} is {kind_of(node)}, not an index or a pair")
        if len(found) > n:
            break
    if sorted(found) != list(range(n)):
        raise Invalid("the indices at the leaves are not each sequence's exactly once")
    return found


def value(instance: dict, answer) -> float:
    sequences = instance["sequences"]
    n = len(sequences)
    if type(answer) is not list:
        raise Invalid(f"the answer must be a pair, not {kind_of(answer)}")
    leaves(answer, n)
    # Fitch's algorithm on all sites at once: a node's set of best letters is a 4-bit mask per site, packed in one int
    ones = int("1" * len(sequences[0]), 16)
    packed = [int(s.translate(str.maketrans("ACGT", "1248")), 16) for s in sequences]
    changes = 0

    def sets(node):
        nonlocal changes
        if type(node) is int:
            return packed[node]
        a, b = sets(node[0]), sets(node[1])
        common = a & b
        empty = ones ^ ((common | common >> 1 | common >> 2 | common >> 3) & ones)
        changes += empty.bit_count()
        return common | (empty * 15 & (a | b))

    sets(answer)
    return float(changes)


def canonical(answer: list) -> list:
    """A tree up to where it is rooted and the order within its pairs: its splits, each written as the sorted indices
    on the side without index 0, those with one index on a side left out."""
    if not answer:
        return []
    clades = []

    def below(node):
        if type(node) is int:
            return [node]
        clades.append(below(node[0]) + below(node[1]))
        return clades[-1]

    everything = set(below(answer))
    splits = {tuple(sorted(everything - set(c) if 0 in c else c)) for c in clades}
    return sorted(list(s) for s in splits if 1 < len(s) < len(everything) - 1)


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    length = p["length"]
    lineages = [[rng.randrange(4) for _ in range(length)]]
    while len(lineages) < p["n"]:
        parent = lineages.pop(rng.randrange(len(lineages)))
        for _ in range(2):
            q = rng.uniform(0, p["change"])
            lineages.append([(c + rng.randint(1, 3)) % 4 if rng.random() < q else c for c in parent])
    rng.shuffle(lineages)
    return {"sequences": ["".join(LETTERS[c] for c in s) for s in lineages]}


def describe(p: dict) -> str:
    return (f"Each has {p['n']} sequences of {p['length']} letters, copied from one random sequence down a random "
            f"binary tree: on each edge every letter changes to one of the three other letters, chosen at random, "
            f"with a probability drawn for the edge uniformly from 0 to {p['change']}. The sequences come in random "
            f"order.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {
    "n60-l200-c50": {"n": 60, "length": 200, "change": 0.5},
    "n70-l300-c45": {"n": 70, "length": 300, "change": 0.45},
    "n80-l200-c45": {"n": 80, "length": 200, "change": 0.45},
    "n90-l200-c45": {"n": 90, "length": 200, "change": 0.45},
    "n100-l200-c40": {"n": 100, "length": 200, "change": 0.4},
    "n100-l250-c45": {"n": 100, "length": 250, "change": 0.45},
    "n110-l200-c45": {"n": 110, "length": 200, "change": 0.45},
    "n120-l200-c40": {"n": 120, "length": 200, "change": 0.4},
}

FAMILY = Family(
    name="maximum-parsimony", module="parsimony", function="join",
    arguments=(Argument("sequences", "list[str]", "n sequences of equal length over the letters A, C, G and T, "
                                                  "numbered 0 to n - 1"),),
    returns="list",
    task="The function joins the sequences into a binary tree whose leaves are the sequences: each pair in the answer "
         "is an inner node, joined by an edge to each of its two entries. Every inner node also gets a sequence of "
         "the same length, chosen freely; an edge costs the number of positions at which the sequences at its two "
         "ends differ, and the cost of the tree is the least total cost of its edges over all choices of the inner "
         "nodes' sequences. The smaller the cost of the tree, the better.",
    answer="the tree as nested pairs: a list [a, b] of two entries, each either the number of a sequence or again such "
           "a pair.",
    validity=("the answer is a pair, and every pair in it is a list of two entries, each an integer between 0 and n - 1 "
              "or a pair;",
              "every number from 0 to n - 1 appears once in the answer, and none twice."),
    better="for a smaller cost",
    example="with `sequences = [\"AAC\", \"AAG\", \"TTC\", \"TTG\"]`, `join(sequences, 0)` could return `[[0, 1], [2, "
            "3]]`, which costs 4: with AAC at the pair [0, 1], TTC at [2, 3] and AAC at the whole tree, the edge to "
            "AAG costs 1, the edge to TTG 1 and the edge between AAC and TTC 2. `[[0, 2], [1, 3]]` would cost 5, "
            "and so would `[0, [2, [1, 3]]]`. `[[0, 1], [2, 2]]` would give sequence 2 twice and leave out "
            "sequence 3.",
    sense="min", relative=True, epsilon=0.005, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
