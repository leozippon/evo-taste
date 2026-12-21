"""Circle packing: place circles of given radii without overlap so that the smallest square (with sides parallel to the
axes) that holds them all is as small as possible.

Instances are circles of integer radii drawn uniformly from a range, as in the unequal-circle sets of Huang et al. and
of the packomania records, but random. Answers are centres given as finite numbers, checked in floating point with
a margin of TOLERANCE: two circles may overlap by less than that, which no answer can use to gain anything measurable.
No optimum is known; the reference value is the strong program's on the host with REFERENCE_EFFORT times its search
(its rounds extend the candidate-sized run, so it is never worse than the strong program itself).
"""

from __future__ import annotations

import random

import numpy as np

from evotaste.open_tasks.core import Argument, Family, Invalid, float_list, host_call, list_of

REFERENCE_EFFORT = 8
TOLERANCE = 1e-6  # how much two circles may overlap
LIMIT = 10 ** 6  # the largest coordinate an answer may use


def value(instance: dict, answer) -> float:
    radii = instance["radii"]
    n = len(radii)
    xy = np.array([float_list(c, f"the answer[{i}]", 2, -LIMIT, LIMIT)
                   for i, c in enumerate(list_of(answer, "the answer", n))])
    r = np.array(radii, float)
    gap = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) - (r[:, None] + r[None, :])
    gap[np.diag_indices(n)] = 0
    if (gap < -TOLERANCE).any():
        i, j = np.unravel_index(int(np.argmin(gap)), gap.shape)
        raise Invalid(f"circles {min(i, j)} and {max(i, j)} overlap: their centres are {gap[i, j] + r[i] + r[j]:.9g} "
                      f"apart, less than {r[i] + r[j]:g}")
    return float(max((xy[:, 0] + r).max() - (xy[:, 0] - r).min(), (xy[:, 1] + r).max() - (xy[:, 1] - r).min()))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    lo, hi = p["radii"]
    return {"radii": [rng.randint(lo, hi) for _ in range(p["n"])]}


def describe(p: dict) -> str:
    lo, hi = p["radii"]
    return f"Each has {p['n']} circles whose radii are integers drawn uniformly from {lo} to {hi}."


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


SETTINGS = {  # with fewer circles the search stays far from its best; with radii spread widely, close to the greedy
    "n25-r10-100": {"n": 25, "radii": [10, 100]},
    "n30-r10-50": {"n": 30, "radii": [10, 50]},
    "n35-r30-60": {"n": 35, "radii": [30, 60]},
    "n45-r20-50": {"n": 45, "radii": [20, 50]},
    "n50-r30-60": {"n": 50, "radii": [30, 60]},
    "n55-r25-50": {"n": 55, "radii": [25, 50]},
    "n60-r20-40": {"n": 60, "radii": [20, 40]},
    "n70-r30-60": {"n": 70, "radii": [30, 60]},
}

FAMILY = Family(
    name="circle-packing", module="circles", function="pack",
    arguments=(Argument("radii", "list[int]", "the radii of the circles, positive integers"),),
    returns="list[list[float]]",
    task="The function places circles of the given radii in the plane so that no two overlap: circle i, with centre "
         "(x, y), covers the points within `radii[i]` of it. Circles may touch. The square that holds them is the "
         "smallest square with sides parallel to the axes that contains every circle; its side is the larger of "
         "max(x + r) - min(x - r) and max(y + r) - min(y - r) over the circles. The smaller that side, the better.",
    answer="a list `centre` with one entry per circle, in the order of `radii`: `centre[i]` is [x, y], the centre of "
           "circle i, two numbers (int or float).",
    validity=("`centre` has len(radii) entries, each a list of two finite numbers between -1000000 and 1000000;",
              "no two circles overlap: for all i != j, the distance between centre[i] and centre[j] is at least "
              "radii[i] + radii[j] - 0.000001 (circles that touch up to rounding are allowed)."),
    better="for a smaller square",
    example="`pack([2, 1, 1], 0)` could return `[[0, 0], [3, 0], [0, 3]]`: the circles of radius 1 touch the circle of "
            "radius 2 and do not overlap each other; the square from -2 to 4 across and from -2 to 4 up holds them "
            "all, so its side is 6.",
    sense="min", relative=True, epsilon=0.01, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
