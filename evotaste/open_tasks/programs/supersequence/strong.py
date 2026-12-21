# Strong: beam search over how far the supersequence has got in each string: from every state of the beam, append each
# letter that comes next in some string; keep the WIDTH distinct states with the fewest letters left in all strings
# together, until a state has finished every string. The first round breaks ties in a fixed order, later rounds at
# random; the shortest supersequence found is returned. The amount of search is counted in expanded states, so that it
# scales with the instance.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 150000  # expanded states at EFFORT 1, weighted by the number of strings over 10
WIDTH = 100


def _beam(M, lengths, alphabet, rng, work):
    k = len(lengths)
    rows = np.arange(k)
    states = np.zeros((1, k), int)
    steps = []  # per letter appended: the parent state of each state, and the letter
    while not (states == lengths).all(1).any():
        F = M[rows, states]
        new, parent, letter = [], [], []
        for c in range(len(alphabet)):
            moved = F == c
            ok = np.flatnonzero(moved.any(1))
            new.append(states[ok] + moved[ok])
            parent.append(ok)
            letter.append(np.full(len(ok), c))
        new, parent, letter = np.vstack(new), np.concatenate(parent), np.concatenate(letter)
        work[0] += len(new) * k / 10
        _, first = np.unique(new, axis=0, return_index=True)
        left = (lengths - new[first]).sum(1).astype(float)
        if rng is not None:
            left += rng.random(len(first)) * 0.999
        keep = first[np.argsort(left, kind="stable")[:WIDTH]]
        states = new[keep]
        steps.append((parent[keep], letter[keep]))
    i = int(np.flatnonzero((states == lengths).all(1))[0])
    out = []
    for parent, letter in reversed(steps):
        out.append(alphabet[letter[i]])
        i = parent[i]
    return "".join(reversed(out))


def merge(strings, seed):
    rng = random.Random(seed)
    alphabet = sorted(set("".join(strings)))
    code = {c: i for i, c in enumerate(alphabet)}
    longest = max(map(len, strings))
    M = np.full((len(strings), longest + 1), -1)
    for i, s in enumerate(strings):
        M[i, :len(s)] = [code[c] for c in s]
    lengths = np.array([len(s) for s in strings])
    work = [0]
    best = _beam(M, lengths, alphabet, None, work)
    while work[0] < EFFORT * WORK:
        found = _beam(M, lengths, alphabet, np.random.default_rng(rng.randrange(2 ** 32)), work)
        if len(found) < len(best):
            best = found
    return best
