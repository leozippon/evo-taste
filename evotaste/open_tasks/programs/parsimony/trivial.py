# Trivial: the sequences joined in their given order, each to the tree of those before it.
def join(sequences, seed):
    tree = 0
    for i in range(1, len(sequences)):
        tree = [tree, i]
    return tree
