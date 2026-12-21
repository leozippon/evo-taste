# Strong: the standard program's drawing, then moves of single vertices. In random order, each vertex tries its own
# point, CANDIDATES random free points of the grid, and as many free points near its own and near the middle of its
# neighbours, and goes to the one where its edges cross the fewest other edges, if that is fewer than where it is. When
# a whole pass moves no vertex, the drawing is kept if it crosses no more than the one before the last kick, and one to
# three random vertices are put on random free points (a kick). The best drawing seen is returned. The search is
# counted in candidate points times edges checked.
import math
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 8000000  # candidate points times edges checked at EFFORT 1
CANDIDATES = 24


def turn(p, q, r):
    return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                   - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))


def within(p, q, r):
    return ((np.minimum(p[..., 0], q[..., 0]) <= r[..., 0]) & (r[..., 0] <= np.maximum(p[..., 0], q[..., 0]))
            & (np.minimum(p[..., 1], q[..., 1]) <= r[..., 1]) & (r[..., 1] <= np.maximum(p[..., 1], q[..., 1])))


def count(xy, candidates, near, others):
    """For a vertex at each candidate point: the crossings of its edges to the vertices `near` with the edges `others`
    (pairs of vertices, none of them the vertex) and with each other."""
    if not len(near):
        return np.zeros(len(candidates), dtype=int)
    P = candidates[:, None, None, :]
    U = xy[near][None, :, None, :]
    total = np.zeros(len(candidates), dtype=int)
    if len(others):
        A, B = xy[others[:, 0]][None, None], xy[others[:, 1]][None, None]
        t1, t2, t3, t4 = turn(P, U, A), turn(P, U, B), turn(A, B, P), turn(A, B, U)
        meet = (((t1 * t2 < 0) & (t3 * t4 < 0)) | ((t1 == 0) & within(P, U, A)) | ((t2 == 0) & within(P, U, B))
                | ((t3 == 0) & within(A, B, P)) | ((t4 == 0) & within(A, B, U)))
        at_a = near[:, None] == others[None, :, 0]  # the edge shares the neighbour: crossing only along each other
        at_b = near[:, None] == others[None, :, 1]
        W = np.where(at_a[..., None], xy[others[:, 1]][None], xy[others[:, 0]][None])[None]
        along = (turn(U, P, W) == 0) & (((P - U) * (W - U)).sum(-1) > 0)
        total += np.where((at_a | at_b)[None], along, meet).sum((1, 2))
    Q, N1, N2 = candidates[:, None, None, :], xy[near][None, :, None, :], xy[near][None, None, :, :]
    along = (turn(Q, N1, N2) == 0) & (((N1 - Q) * (N2 - Q)).sum(-1) > 0)
    return total + np.triu(along, 1).sum((1, 2))


def greedy(n, edges, size, neighbours):
    lattice = np.linspace(0, size, math.ceil(math.sqrt(2 * n))).round().astype(int)
    lattice = np.array([[x, y] for x in lattice for y in lattice])
    xy = np.zeros((n, 2), dtype=int)
    placed = np.zeros(n, dtype=bool)
    taken = set()
    for v in sorted(range(n), key=lambda v: (-len(neighbours[v]), v)):
        near = np.array([u for u in neighbours[v] if placed[u]], dtype=int)
        others = edges[placed[edges[:, 0]] & placed[edges[:, 1]]]
        free = np.array([p for p in lattice.tolist() if tuple(p) not in taken])
        middle = xy[near].mean(0) if len(near) else np.array([size / 2, size / 2])
        crossings = count(xy, free, near, others)
        best = np.lexsort((((free - middle) ** 2).sum(1), crossings))[0]
        xy[v] = free[best]
        placed[v] = True
        taken.add(tuple(free[best]))
    return xy


def draw(n, edges, size, seed):
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    edges = np.array(edges).reshape(-1, 2)
    neighbours = [[] for _ in range(n)]
    for u, v in edges:
        neighbours[u].append(v)
        neighbours[v].append(u)
    near = [np.array(nb, dtype=int) for nb in neighbours]
    others = [edges[(edges[:, 0] != v) & (edges[:, 1] != v)] for v in range(n)]
    xy = greedy(n, edges, size, neighbours)
    occupied = np.zeros((size + 1, size + 1), dtype=bool)
    occupied[xy[:, 0], xy[:, 1]] = True
    work = 0

    def move(v, candidates):
        """Put v on the candidate (after its own point, first) where its edges cross the fewest; the change."""
        nonlocal work
        candidates = candidates[~occupied[candidates[:, 0], candidates[:, 1]]]
        candidates = np.vstack([xy[v][None], candidates])
        work += len(candidates) * max(1, len(near[v])) * len(others[v])
        crossings = count(xy, candidates, near[v], others[v])
        best = int(np.argmin(crossings))
        if crossings[best] >= crossings[0]:
            return 0
        occupied[xy[v][0], xy[v][1]] = False
        xy[v] = candidates[best]
        occupied[xy[v][0], xy[v][1]] = True
        return int(crossings[best] - crossings[0])

    def around(point, spread):
        return np.clip(np.round(point + nprng.normal(0, spread, (CANDIDATES, 2))), 0, size).astype(int)

    current = 0  # crossings counted from the start
    best, best_xy = 0, xy.copy()
    kept, kept_xy = 0, xy.copy()
    while work < EFFORT * WORK:
        moved = False
        for v in rng.sample(range(n), n):
            middle = xy[near[v]].mean(0) if len(near[v]) else xy[v]
            candidates = np.vstack([nprng.integers(0, size + 1, (CANDIDATES, 2)), around(xy[v], 3),
                                    around(middle, 3)])
            change = move(v, candidates)
            current += change
            moved |= change < 0
            if work >= EFFORT * WORK:
                break
        if current < best:
            best, best_xy = current, xy.copy()
        if moved and work < EFFORT * WORK:
            continue
        if current <= kept:
            kept, kept_xy = current, xy.copy()
        else:
            current, xy[:] = kept, kept_xy
            occupied[:] = False
            occupied[xy[:, 0], xy[:, 1]] = True
        for v in rng.sample(range(n), rng.randint(1, 3)):
            free = nprng.integers(0, size + 1, (8, 2))
            free = free[~occupied[free[:, 0], free[:, 1]]][:1]
            if len(free):
                before = count(xy, xy[v][None], near[v], others[v])[0]
                after = count(xy, free, near[v], others[v])[0]
                occupied[xy[v][0], xy[v][1]] = False
                xy[v] = free[0]
                occupied[xy[v][0], xy[v][1]] = True
                current += int(after - before)
    return best_xy.tolist()
