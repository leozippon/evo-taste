# Invalid: each sequence paired with its nearest one, and the pairs joined in order (a plausible slip: every sequence
# is in its own pair and again in the pair of each sequence it is nearest to).
def join(sequences, seed):
    n = len(sequences)

    def differ(i, j):
        return sum(a != b for a, b in zip(sequences[i], sequences[j]))

    tree = None
    for i in range(n):
        j = min((j for j in range(n) if j != i), key=lambda j: differ(i, j))
        tree = [i, j] if tree is None else [tree, [i, j]]
    return tree
