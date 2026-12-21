# Strong: rounds of beam search over the chain's first beads: from every kept partial chain each free neighbouring
# point of its last bead is tried, and the partial chains with the most contacts (then, for an H bead, the most occupied
# neighbours, then at random) are kept; the beam is 40 chains wide in the first round and half as wide again in each
# next round. The chain with the most contacts of all rounds is returned. The amount of search is counted in partial
# chains tried, and a round once begun is finished.
import random

EFFORT = 1.0  # scales the amount of search
WORK = 240000  # partial chains tried at EFFORT 1
STEP = {"U": (0, 1), "R": (1, 0), "D": (0, -1), "L": (-1, 0)}


def fold(sequence, seed):
    rng = random.Random(seed)
    n = len(sequence)
    work, width = 0, 40
    best, best_contacts = "R" * (n - 1), -1
    while work < EFFORT * WORK:
        start = frozenset([(0, 0)])
        beam = [(0, (0, 0), start, start if sequence[0] == "H" else frozenset(), "")]
        for i in range(1, n):
            tried = []
            for b, (contacts, (x, y), occupied, hs, moves) in enumerate(beam):
                for m, (dx, dy) in STEP.items():
                    p = (x + dx, y + dy)
                    if p in occupied:
                        continue
                    work += 1
                    gain = near = 0
                    for ex, ey in STEP.values():
                        q = (p[0] + ex, p[1] + ey)
                        if q in occupied:
                            near += 1
                            gain += q in hs and q != (x, y)
                    if sequence[i] != "H":
                        gain = near = 0
                    tried.append((contacts + gain, near, rng.random(), b, m, p))
            tried.sort(reverse=True)
            if not tried:
                break
            beam = [(c, p, beam[b][2] | {p}, beam[b][3] | {p} if sequence[i] == "H" else beam[b][3], beam[b][4] + m)
                    for c, _, _, b, m, p in tried[:width]]
        else:
            contacts, *_, moves = max(beam, key=lambda s: s[0])
            if contacts > best_contacts:
                best, best_contacts = moves, contacts
        width = width * 3 // 2
    return best
