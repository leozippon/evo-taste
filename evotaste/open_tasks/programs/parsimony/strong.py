# Strong: stepwise addition in the given order, then subtree pruning and regrafting, then the parsimony ratchet.
# Sets of best letters are Fitch's, for all sites at once (4 bits a site, packed in one int). For every branch the sets
# of the part on each side are known; a part cut off and put on a branch of the rest costs, at each site, the fewest
# changes joining three sets at one node, less what the branch cost before, so every branch of the rest is weighed in
# one pass that carries the sets of the rest outward from the cut. A descent cuts parts in random order and moves each
# to its best branch while that lowers the cost. The ratchet then repeats: a random quarter of the sites counts twice,
# the descent runs under these weights and again under the true ones, and the tree is kept when it costs no more than
# before. The cheapest tree seen is returned. The amount of search is counted in branches weighed.
import random

EFFORT = 1.0  # scales the amount of search
WORK = 160000  # branches weighed at EFFORT 1


def join(sequences, seed):
    rng = random.Random(seed)
    n, sites = len(sequences), len(sequences[0])
    ones = int("1" * sites, 16)
    leaf = [int(s.translate(str.maketrans("ACGT", "1248")), 16) for s in sequences]
    work = 0

    def present(x):
        """The sites where a set is not empty (bit 0 of each site's 4 bits)."""
        return (x | x >> 1 | x >> 2 | x >> 3) & ones

    def fitch(a, b):
        common = a & b
        empty = ones ^ present(common)
        return common | (empty * 15 & (a | b))

    def sides(nb):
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

    def length(nb, weight):
        total = 0

        def down(node, parent):
            nonlocal total
            if node < n:
                return leaf[node]
            a, b = [down(c, node) for c in nb[node] if c != parent]
            common = a & b
            empty = ones ^ present(common)
            total += empty.bit_count() + (empty & weight).bit_count()
            return common | (empty * 15 & (a | b))

        top = down(nb[0][0], 0) & leaf[0]
        empty = ones ^ present(top)
        return total + empty.bit_count() + (empty & weight).bit_count()

    # stepwise addition
    nb = {0: [n], 1: [n], 2: [n], n: [0, 1, 2]}
    for x in range(3, n):
        side = sides(nb)
        best, where = None, None
        for (u, v) in side:
            if u < v:
                hit = present(leaf[x] & fitch(side[u, v], side[v, u])).bit_count()
                if best is None or hit > best:
                    best, where = hit, (u, v)
        u, v = where
        w = n + x - 2
        nb[u][nb[u].index(v)] = w
        nb[v][nb[v].index(u)] = w
        nb[w] = [u, v, x]
        nb[x] = [w]

    def descend(nb, weight):
        """Moves of cut parts to their best branches while one lowers the cost under the weights."""
        nonlocal work
        total = sites + weight.bit_count()

        def count(x):
            return x.bit_count() + (x & weight).bit_count()

        improved = True
        while improved and work < EFFORT * WORK:
            improved = False
            side = sides(nb)
            cuts = [(u, v) for u in range(n, 2 * n - 2) for v in nb[u]]
            rng.shuffle(cuts)
            for u, v in cuts:
                if v not in nb[u] or work >= EFFORT * WORK:
                    continue
                a, b = [w for w in nb[u] if w != v]
                part = side[u, v]

                def added(p, q):  # the cost of the part on the branch between sets p and q, less the branch's own
                    pq = p & q
                    return total - count(present(part & pq)) - count(present((part & p) | (part & q) | pq)) \
                        + count(present(pq))

                best, target = added(side[u, a], side[u, b]), None
                stack = [(a, b, side[u, b]), (b, a, side[u, a])]
                while stack:
                    q, t, toward = stack.pop()
                    if q < n:
                        continue
                    s1, s2 = [w for w in nb[q] if w != t and w != u]
                    for s, o in ((s1, s2), (s2, s1)):
                        rest = fitch(toward, side[q, o])
                        c = added(rest, side[q, s])
                        work += 1
                        if c < best:
                            best, target = c, (s, q)
                        stack.append((s, q, rest))
                if target is not None:
                    s, q = target
                    nb[a][nb[a].index(u)] = b
                    nb[b][nb[b].index(u)] = a
                    nb[s][nb[s].index(q)] = u
                    nb[q][nb[q].index(s)] = u
                    nb[u] = [v, s, q]
                    side = sides(nb)
                    improved = True

    descend(nb, 0)
    cost = length(nb, 0)
    best, best_nb = cost, {k: list(x) for k, x in nb.items()}
    while work < EFFORT * WORK:
        trial = {k: list(x) for k, x in nb.items()}
        weight = sum(1 << 4 * i for i in range(sites) if rng.random() < 0.25)
        descend(trial, weight)
        descend(trial, 0)
        now = length(trial, 0)
        if now <= cost:
            nb, cost = trial, now
            if now < best:
                best, best_nb = now, {k: list(x) for k, x in nb.items()}

    def nested(node, parent):
        if node < n:
            return node
        return [nested(c, node) for c in best_nb[node] if c != parent]

    return [0, nested(best_nb[0][0], 0)]
