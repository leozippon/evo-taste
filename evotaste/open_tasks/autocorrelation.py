"""Low autocorrelation: a sequence of n signs (+1 and -1) whose aperiodic autocorrelations C_k = sum_i s_i s_(i+k)
are small, minimising sum_k w_k C_k^2 (the low autocorrelation binary sequence problem, Golay's merit factor, with a
weight per shift drawn for each instance so that the published optima do not apply).

The energy is a quartic in the signs and its landscape is rugged; branch and bound reaches about 66 signs with years of
computer time, and an integer program has to linearise products of four signs. No optimum is known; the reference value
is the strong program's on the host with REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run,
so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, int_list

REFERENCE_EFFORT = 8


def value(instance: dict, answer) -> float:
    n, weights = instance["n"], instance["weights"]
    s = int_list(answer, "the answer", n)
    for i, x in enumerate(s):
        if x not in (1, -1):
            raise Invalid(f"the answer[{i}] = {x} is neither 1 nor -1")
    return float(sum(w * sum(s[i] * s[i + k] for i in range(n - k)) ** 2 for k, w in enumerate(weights, 1)))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    return {"n": p["n"], "weights": [rng.randint(1, p["weight"]) for _ in range(p["n"] - 1)]}


def describe(p: dict) -> str:
    return f"Each instance has n = {p['n']} and each weight drawn uniformly from the integers 1 to {p['weight']}."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def canonical(answer: list) -> list:
    """The least of the sequence turned around, negated and with every other sign negated, which keep the energy."""
    alternated = [x if i % 2 == 0 else -x for i, x in enumerate(answer)]
    forms = []
    for s in (answer, alternated):
        for t in (s, s[::-1]):
            forms += [list(t), [-x for x in t]]
    return min(forms)


SETTINGS = {
    "n40-w10": {"n": 40, "weight": 10},
    "n44-w100": {"n": 44, "weight": 100},
    "n48-w10": {"n": 48, "weight": 10},
    "n52-w100": {"n": 52, "weight": 100},
    "n56-w10": {"n": 56, "weight": 10},
    "n60-w100": {"n": 60, "weight": 100},
    "n64-w10": {"n": 64, "weight": 10},
    "n72-w100": {"n": 72, "weight": 100},
}

FAMILY = Family(
    name="low-autocorrelation", module="autocorrelation", function="signs",
    arguments=(Argument("n", "int", "the length of the sequence"),
               Argument("weights", "list[int]", "n - 1 positive integers, weights[k - 1] the weight of shift k")),
    returns="list[int]",
    task="The function chooses a sequence s of n signs, each 1 or -1. For each shift k from 1 to n - 1, C_k is the sum "
         "of s[i] * s[i + k] over i from 0 to n - 1 - k. The smaller the energy, the sum of weights[k - 1] * C_k ** 2 "
         "over the shifts, the better.",
    answer="a list of n integers, each 1 or -1.",
    validity=("the answer is a list of n integers;", "each is 1 or -1."),
    better="for a smaller energy",
    example="with `n = 4` and `weights = [3, 2, 1]`, `signs(4, [3, 2, 1], 0)` could return `[1, 1, 1, 1]`, where C_1 = "
            "3, C_2 = 2 and C_3 = 1, of energy 3 * 9 + 2 * 4 + 1 * 1 = 36. `[1, 1, -1, 1]` has C_1 = -1, C_2 = 0 and "
            "C_3 = 1, of energy 4. `[1, 0, 1, 1]` is not valid.",
    sense="min", relative=True, epsilon=0.1, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference, canonical=canonical)
