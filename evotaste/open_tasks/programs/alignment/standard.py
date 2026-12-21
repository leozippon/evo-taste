# Standard: progressive alignment in the given order: the second sequence aligned to the first, then each next one to
# the alignment so far, by the table of least costs of a sequence against the alignment's columns (a letter against a
# column costs its pairs with the column's letters and gaps; a column can face a gap, a letter a new column of gaps).
import numpy as np

GAP = 2
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def realign(seq, rows):
    """`seq` (codes) aligned against the alignment `rows` (k x m codes, 4 a gap): the new alignment, seq last."""
    k, m = rows.shape
    counts = np.stack([(rows == x).sum(0) for x in range(4)])  # 4 x m
    letters = counts.sum(0)
    M = GAP * (k - letters)[None, :] + letters[None, :] - counts[seq]  # len(seq) x m: a letter against a column
    G = GAP * letters  # a column against a gap
    U = GAP * k  # a letter against a new column of gaps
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
            columns.append(np.r_[np.full(k, 4), seq[i - 1]]); i -= 1
    return np.array(columns[::-1], dtype=np.int64).T


def align(sequences, seed):
    codes = [np.array([CODE[x] for x in s], dtype=np.int64) for s in sequences]
    rows = codes[0][None, :]
    for seq in codes[1:]:
        rows = realign(seq, rows)
    return ["".join("ACGT-"[x] for x in row) for row in rows]
