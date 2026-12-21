# Standard: stepwise addition. The first three sequences make a tree; each further sequence, in the given order, is
# put on the branch where it adds the fewest changes (the first such branch). A node's set of best letters at a site
# is Fitch's: for every branch the sets of the two sides are known, and a sequence put on the branch adds one change at
# each site where its letter is in neither their common letters nor, when they have none in common, their union.
def join(sequences, seed):
    n = len(sequences)
    ones = int("1" * len(sequences[0]), 16)
    leaf = [int(s.translate(str.maketrans("ACGT", "1248")), 16) for s in sequences]

    def fitch(a, b):
        common = a & b
        empty = ones ^ ((common | common >> 1 | common >> 2 | common >> 3) & ones)
        return common | (empty * 15 & (a | b))

    nb = {0: [n], 1: [n], 2: [n], n: [0, 1, 2]}  # an unrooted tree: neighbours of each node; leaves are 0..n-1

    def sides():
        """For every branch (u, v): the sets of the part on v's side."""
        side = {}
        order, stack = [], [(0, None)]
        while stack:
            node, parent = stack.pop()
            order.append((node, parent))
            stack += [(c, node) for c in nb[node] if c != parent]
        for node, parent in reversed(order):
            if parent is not None:
                kids = [c for c in nb[node] if c != parent]
                side[parent, node] = leaf[node] if not kids else fitch(side[node, kids[0]], side[node, kids[1]])
        for node, parent in order:
            for c in nb[node]:
                if c != parent:
                    side[c, node] = leaf[node] if node < n else fitch(*[side[node, x] for x in nb[node] if x != c])
        return side

    for x in range(3, n):
        side = sides()
        best, where = None, None
        for (u, v) in side:
            if u < v:
                a, b = side[u, v], side[v, u]
                common = a & b
                empty = ones ^ ((common | common >> 1 | common >> 2 | common >> 3) & ones)
                f = common | (empty * 15 & (a | b))
                hit = leaf[x] & f
                cost = -((hit | hit >> 1 | hit >> 2 | hit >> 3) & ones).bit_count()
                if best is None or cost < best:
                    best, where = cost, (u, v)
        u, v = where
        w = n + x - 2
        nb[u][nb[u].index(v)] = w
        nb[v][nb[v].index(u)] = w
        nb[w] = [u, v, x]
        nb[x] = [w]

    def nested(node, parent):
        if node < n:
            return node
        return [nested(c, node) for c in nb[node] if c != parent]

    return [0, nested(nb[0][0], 0)]
