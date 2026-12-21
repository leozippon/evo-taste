# Invalid: the chain folded back and forth in place, R and L in turn (a plausible slip that forgets that beads may not
# share a point), so bead 2 lands on bead 0.
def fold(sequence, seed):
    return "".join("RL"[i % 2] for i in range(len(sequence) - 1))
