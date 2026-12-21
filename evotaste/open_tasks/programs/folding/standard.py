# Standard: the beads placed one after another, each on the free neighbouring point that gives the most new contacts
# with the best place of the bead after it counted too, then the nearest to the centre of the beads placed so far, then
# the first of U, R, D, L; at a dead end the last beads are taken back and their next choices tried.
STEP = {"U": (0, 1), "R": (1, 0), "D": (0, -1), "L": (-1, 0)}


def fold(sequence, seed):
    n = len(sequence)
    pos, occupied, moves, choices = [(0, 0)], {(0, 0): 0}, [], []

    def contacts(i, p, occupied):
        """The contacts bead i would make on point p."""
        if sequence[i] != "H":
            return 0
        found = 0
        for ex, ey in STEP.values():
            q = occupied.get((p[0] + ex, p[1] + ey))
            found += q is not None and sequence[q] == "H" and q != i - 1
        return found

    def options(i):
        x, y = pos[-1]
        cx, cy = sum(p[0] for p in pos) / i, sum(p[1] for p in pos) / i
        out = []
        for order, (m, (dx, dy)) in enumerate(STEP.items()):
            p = (x + dx, y + dy)
            if p in occupied:
                continue
            gain = contacts(i, p, occupied)
            if i + 1 < len(sequence):
                occupied[p] = i
                gain += max([contacts(i + 1, (p[0] + ex, p[1] + ey), occupied) for ex, ey in STEP.values()
                             if (p[0] + ex, p[1] + ey) not in occupied], default=0)
                del occupied[p]
            out.append((-gain, (p[0] - cx) ** 2 + (p[1] - cy) ** 2, order, m, p))
        return sorted(out)

    while len(pos) < n:
        i = len(pos)
        if len(choices) < i:
            choices.append(options(i))
        if not choices[i - 1]:
            choices.pop()
            del occupied[pos.pop()]
            moves.pop()
            continue
        *_, m, p = choices[i - 1].pop(0)
        pos.append(p)
        occupied[p] = i
        moves.append(m)
    return "".join(moves)
