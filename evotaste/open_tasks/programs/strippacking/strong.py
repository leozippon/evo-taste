# Strong: the best-fit rule of Burke, Kendall and Whitwell on the skyline (at the lowest stretch of the skyline, the
# widest rectangle that fits it, put against its higher neighbour; where none fits, the stretch is raised to its lower
# neighbour), then repeated with a random fitting rectangle chosen instead at a few steps; the lowest packing kept.
import random

EFFORT = 1.0  # scales the number of repetitions
ROUNDS = 500
NOISE = 0.05


def _best_fit(width, rects, rng, noise):
    left = set(range(len(rects)))
    sky = [[0, 0, width]]  # the skyline: stretches [x, y, length], left to right
    corner = [None] * len(rects)
    top = 0
    while left:
        s = min(range(len(sky)), key=lambda k: (sky[k][1], sky[k][0]))
        x, y, gap = sky[s]
        fits = [i for i in left if rects[i][0] <= gap]
        if not fits:  # waste: raise the stretch to its lower neighbour
            sky[s][1] = min(sky[k][1] for k in (s - 1, s + 1) if 0 <= k < len(sky))
        else:
            if noise and rng.random() < noise:
                i = rng.choice(sorted(fits))
            else:
                i = max(fits, key=lambda i: (rects[i][0], rects[i][1], -i))
            w, h = rects[i]
            left.remove(i)
            higher_left = (sky[s - 1][1] if s > 0 else float("inf")) >= (sky[s + 1][1] if s + 1 < len(sky)
                                                                          else float("inf"))
            at = x if higher_left else x + gap - w
            corner[i] = [at, y]
            top = max(top, y + h)
            rest = [[x + w, y, gap - w]] if higher_left else [[x, y, gap - w]]
            placed = [[at, y + h, w]]
            sky[s:s + 1] = (placed + rest if higher_left else rest + placed) if gap > w else placed
        merged = []
        for stretch in sky:
            if merged and merged[-1][1] == stretch[1]:
                merged[-1][2] += stretch[2]
            else:
                merged.append(stretch)
        sky = merged
    return top, corner


def place(width, rectangles, seed):
    rng = random.Random(seed)
    best, corner = _best_fit(width, rectangles, rng, 0)
    for _ in range(int(EFFORT * ROUNDS)):
        top, c = _best_fit(width, rectangles, rng, NOISE)
        if top < best:
            best, corner = top, c
    return corner
