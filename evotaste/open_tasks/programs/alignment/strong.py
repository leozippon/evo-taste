# Strong: progressive alignment along a guide order (the two sequences closest by their counts of three-letter words
# first, then always the sequence closest to one already in), each sequence aligned to the alignment so far by the table
# of least costs against its columns; then refinement: each sequence in turn, in random order, is taken out and aligned
# afresh against the others, which never costs more, while a round lowers the cost. Then an iterated search: two or
# three random sequences are taken out and aligned back in random order, the refinement runs again, and the result is
# kept when it costs no more. The cheapest alignment seen is returned. The amount of search is counted in cells of the
# tables filled.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 5000000  # table cells at EFFORT 1
GAP = 2
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def align(sequences, seed):
    rng = random.Random(seed)
    k = len(sequences)
    codes = [np.array([CODE[x] for x in s], dtype=np.int64) for s in sequences]
    work = 0

    def realign(seq, rows):
        nonlocal work
        r, m = rows.shape
        work += (len(seq) + 1) * (m + 1)
        counts = np.stack([(rows == x).sum(0) for x in range(4)])
        letters = counts.sum(0)
        M = GAP * (r - letters)[None, :] + letters[None, :] - counts[seq]
        G = GAP * letters
        U = GAP * r
        P = np.r_[0, np.cumsum(G)]
        H = np.zeros((len(seq) + 1, m + 1), dtype=np.int64)
        H[0] = P
        for i in range(1, len(seq) + 1):
            A = np.empty(m + 1, dtype=np.int64)
            A[0] = H[i - 1, 0] + U
            A[1:] = np.minimum(H[i - 1, :-1] + M[i - 1], H[i - 1, 1:] + U)
            H[i] = P + np.minimum.accumulate(A - P)
        columns, i, j = [], len(seq), m
        while i or j:
            if i and j and H[i, j] == H[i - 1, j - 1] + M[i - 1, j - 1]:
                columns.append(np.r_[rows[:, j - 1], seq[i - 1]]); i -= 1; j -= 1
            elif j and H[i, j] == H[i, j - 1] + G[j - 1]:
                columns.append(np.r_[rows[:, j - 1], 4]); j -= 1
            else:
                columns.append(np.r_[np.full(r, 4), seq[i - 1]]); i -= 1
        return np.array(columns[::-1], dtype=np.int64).T

    def cost(rows):
        counts = np.stack([(rows == x).sum(0) for x in range(4)])
        letters = counts.sum(0)
        return int(((letters * letters - (counts * counts).sum(0)) // 2 + GAP * letters * (len(rows) - letters)).sum())

    def without(rows, order, out):
        """The alignment of the rows not in `out` (gap-only columns dropped) and their sequence numbers."""
        keep = [x for x in range(len(order)) if order[x] not in out]
        sub = rows[keep]
        return sub[:, (sub != 4).any(0)], [order[x] for x in keep]

    words = np.zeros((k, 64))
    for t, c in enumerate(codes):
        for w in c[:-2] * 16 + c[1:-1] * 4 + c[2:]:
            words[t, w] += 1
    D = np.abs(words[:, None, :] - words[None, :, :]).sum(-1) + np.eye(k) * 1e9
    a, b = np.unravel_index(int(np.argmin(D)), D.shape)
    order = [int(a)]
    rows = codes[int(a)][None, :]
    while len(order) < k:
        rest = [t for t in range(k) if t not in order]
        t = min(rest, key=lambda t: D[t, order].min())
        rows = realign(codes[t], rows)
        order.append(t)

    def refine(rows, order):
        current = cost(rows)
        while work < EFFORT * WORK:
            for t in rng.sample(order, k):
                sub, rest = without(rows, order, {t})
                rows, order = realign(codes[t], sub), rest + [t]
            now = cost(rows)
            if now >= current:
                return rows, order, now
            current = now
        return rows, order, cost(rows)

    rows, order, current = refine(rows, order)
    best, best_order, best_cost = rows, order, current
    while work < EFFORT * WORK:
        out = rng.sample(range(k), rng.randint(2, 3))
        new, new_order = without(rows, order, set(out))
        for t in out:
            new, new_order = realign(codes[t], new), new_order + [t]
        new, new_order, now = refine(new, new_order)
        if now <= current:
            rows, order, current = new, new_order, now
            if now < best_cost:
                best, best_order, best_cost = rows, order, now
    place = {t: x for x, t in enumerate(best_order)}
    return ["".join("ACGT-"[x] for x in best[place[t]]) for t in range(k)]
