"""Strip packing: place rectangles without rotation or overlap in a strip of given width, using the least height.

Instances are random: widths and heights drawn uniformly from integer ranges, wide enough that rows of rectangles of
one height waste room. No optimum is known; the reference value is the strong program's on the host with
REFERENCE_EFFORT times its search (its rounds extend the candidate-sized run, so it is never worse than the strong
program itself). Planted instances (a rectangle cut by guillotine cuts into pieces that fill it exactly, as in Hopper
and Turton's zero-waste sets) were tried first and left out: every program tried stays 8 to 45% above their known
optimum at these sizes, the best-fit rule of Burke, Kendall and Whitwell included, so the score could not separate a
strong program from a standard one.
"""

from __future__ import annotations

import random

from evotaste.open_tasks.core import Argument, Family, Invalid, host_call, kind_of

REFERENCE_EFFORT = 8
LIMIT = 10 ** 9  # the largest y an answer may use


def value(instance: dict, answer) -> float:
    width, rects = instance["width"], instance["rectangles"]
    n = len(rects)
    if type(answer) is not list:
        raise Invalid(f"the answer must be a list, not {kind_of(answer)}")
    if len(answer) != n:
        raise Invalid(f"the answer has {len(answer)} entries, not {n}")
    boxes = []
    for i, (corner, (w, h)) in enumerate(zip(answer, rects)):
        if type(corner) is not list or len(corner) != 2:
            raise Invalid(f"the answer[{i}] is not a list [x, y]")
        x, y = corner
        if type(x) is not int or type(y) is not int:
            raise Invalid(f"the answer[{i}] = [{kind_of(x)}, {kind_of(y)}], not two ints")
        if not 0 <= x <= width - w:
            raise Invalid(f"rectangle {i} at x = {x} does not lie within the strip (0..{width - w})")
        if not 0 <= y <= LIMIT:
            raise Invalid(f"rectangle {i} at y = {y} is outside 0..{LIMIT}")
        boxes.append((x, y, x + w, y + h, i))
    boxes.sort()
    for a in range(n):  # by left edge: only rectangles starting left of a's right edge can overlap it
        x0, y0, x1, y1, i = boxes[a]
        for b in range(a + 1, n):
            u0, v0, u1, v1, j = boxes[b]
            if u0 >= x1:
                break
            if v0 < y1 and y0 < v1:
                raise Invalid(f"rectangles {i} and {j} overlap")
    return float(max(y1 for _, _, _, y1, _ in boxes))


def generate(p: dict, seed: int) -> dict:
    rng = random.Random(seed)
    (wlo, whi), (hlo, hhi) = p["widths"], p["heights"]
    return {"width": p["width"], "rectangles": [[rng.randint(wlo, whi), rng.randint(hlo, hhi)] for _ in range(p["n"])]}


def describe(p: dict) -> str:
    (wlo, whi), (hlo, hhi) = p["widths"], p["heights"]
    return (f"Each has a strip of width {p['width']} and {p['n']} rectangles whose widths are integers drawn uniformly "
            f"from {wlo} to {whi} and whose heights are integers drawn uniformly from {hlo} to {hhi}.")


def reference(instance: dict, seed: int) -> float:
    return value(instance, host_call(FAMILY, "strong", instance, seed, REFERENCE_EFFORT))


def draw(rng: random.Random) -> dict:
    """A setting for the generated training stream: around the fixed settings and wider (never one of them)."""
    while True:
        width = rng.choice([100, 200])
        wlo = rng.randint(width // 10, width // 4)
        p = {"width": width, "n": rng.randint(35, 100), "widths": [wlo, rng.randint(width * 2 // 5, width * 3 // 5)],
             "heights": [rng.randint(3, 10), rng.randint(40, 80)]}
        if p not in SETTINGS.values():
            return p


SETTINGS = {  # rows of rectangles of one height waste more with fewer and wider rectangles, less with more and narrower
    "w100-n40": {"width": 100, "n": 40, "widths": [15, 50], "heights": [5, 60]},
    "w100-n50": {"width": 100, "n": 50, "widths": [15, 50], "heights": [5, 80]},
    "w100-n70": {"width": 100, "n": 70, "widths": [20, 60], "heights": [10, 50]},
    "w100-n100": {"width": 100, "n": 100, "widths": [20, 50], "heights": [5, 60]},
    "w200-n50": {"width": 200, "n": 50, "widths": [30, 100], "heights": [5, 50]},
    "w200-n60": {"width": 200, "n": 60, "widths": [30, 120], "heights": [10, 80]},
    "w200-n80": {"width": 200, "n": 80, "widths": [20, 80], "heights": [5, 70]},
    "w200-n100": {"width": 200, "n": 100, "widths": [50, 100], "heights": [3, 40]},
}

FAMILY = Family(
    name="strip-packing", module="strippacking", function="place",
    arguments=(Argument("width", "int", "the width of the strip"),
               Argument("rectangles", "list[list[int]]", "the rectangles, each as [w, h]: its width w (at most "
                                                         "`width`) and height h, positive integers")),
    returns="list[list[int]]",
    task="The function places rectangles in a strip of the given width that is open upwards: each rectangle keeps "
         "its orientation (w across, h up) and gets the position [x, y] of its lower left corner, so that it covers "
         "x to x + w across and y to y + h up. Rectangles may touch but not overlap. The smaller the height used, "
         "the largest y + h over all rectangles, the better.",
    answer="a list `corner` with one entry per rectangle: `corner[i]` is the position [x, y] of rectangle i, two "
           "integers.",
    validity=("`corner` has len(rectangles) entries, each a list of two integers [x, y];",
              "every rectangle lies in the strip: 0 <= x and x + w <= width, and 0 <= y <= 1000000000;",
              "no two rectangles overlap: they share no area (touching edges or corners is allowed)."),
    better="for a smaller height",
    example="`place(5, [[3, 2], [2, 2], [5, 1]], 0)` could return `[[0, 1], [3, 1], [0, 0]]`: the 5 x 1 rectangle "
            "lies at the bottom and the other two side by side on it, so the height is 3.",
    sense="min", relative=True, epsilon=0.035, settings=SETTINGS, describe=describe, generate=generate, value=value,
    reference=reference)
