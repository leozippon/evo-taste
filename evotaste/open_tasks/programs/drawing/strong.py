# Strong: a force-directed layout of STEPS steps from random places, scaled to the grid, then moves of single vertices.
# The layout uses only sums, products, quotients and square roots, which round alike on every machine. In random order,
# each vertex tries its own point, CANDIDATES random free points of the grid, and as many free points near its own and
# near the middle of its neighbours, and goes to one where its edges cross the fewest other edges, at random among
# equals, unless that is more than where it is. When a whole pass lowers no count, the drawing is kept if it crosses no
# more than the one before the last kick, and one to three random vertices are put on random free points (a kick). The
# best drawing seen is returned. Points are 32-bit integers, which halves the time of a count. The search is counted in
# candidate points times edges checked, plus MOVE a move, the layout not counted.
import math
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 36000000  # candidate points times edges checked at EFFORT 1
CANDIDATES = 16
MOVE = 20000  # the work a move costs besides its checks, so that tiny graphs end too
STEPS = 300  # of the layout


def turn(p, q, r):
    return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1])
                   - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))


def within(p, q, r):
    return ((np.minimum(p[..., 0], q[..., 0]) <= r[..., 0]) & (r[..., 0] <= np.maximum(p[..., 0], q[..., 0]))
            & (np.minimum(p[..., 1], q[..., 1]) <= r[..., 1]) & (r[..., 1] <= np.maximum(p[..., 1], q[..., 1])))


def count(xy, candidates, near, others):
    """For a vertex at each candidate point: the crossings of its edges to the vertices `near` with the edges `others`
    (pairs of vertices, none of them the vertex) and with each other. The four turns decide every pair of edges but
    those on one line and those that share a vertex, which are looked at one by one."""
    if not len(near):
        return np.zeros(len(candidates), dtype=int)
    P = candidates[:, None, None, :]
    U = xy[near][None, :, None, :]
    total = np.zeros(len(candidates), dtype=int)
    if len(others):
        A, B = xy[others[:, 0]][None, None], xy[others[:, 1]][None, None]
        t1, t2, t3, t4 = turn(P, U, A), turn(P, U, B), turn(A, B, P), turn(A, B, U)
        meet = (t1 * t2 <= 0) & (t3 * t4 <= 0)
        at_a = near[:, None] == others[None, :, 0]  # the edge shares the neighbour: crossing only along each other
        at_b = near[:, None] == others[None, :, 1]
        meet &= ~(at_a | at_b)[None]
        c, i, j = np.nonzero((t1 == 0) & (t2 == 0) & ~(at_a | at_b)[None])  # four points on one line
        if len(c):
            p, u, a, b = candidates[c], xy[near[i]], xy[others[j, 0]], xy[others[j, 1]]
            meet[c, i, j] = within(p, u, a) | within(p, u, b) | within(a, b, p) | within(a, b, u)
        c, i, j = np.nonzero((at_a[None] & (t2 == 0)) | (at_b[None] & (t1 == 0)))  # the far end on the line
        if len(c):
            p, u = candidates[c], xy[near[i]]
            w = np.where(at_a[i, j][:, None], xy[others[j, 1]], xy[others[j, 0]])
            meet[c, i, j] = ((p - u) * (w - u)).sum(-1) > 0
        total += meet.sum((1, 2))
    Q, N1, N2 = candidates[:, None, None, :], xy[near][None, :, None, :], xy[near][None, None, :, :]
    along = (turn(Q, N1, N2) == 0) & (((N1 - Q) * (N2 - Q)).sum(-1) > 0)
    return total + np.triu(along, 1).sum((1, 2))


def layout(n, edges, size, nprng, occupied):
    """A force-directed layout: edges pull their ends together in proportion to their length squared, every two
    vertices push each other apart in inverse proportion to their distance, and each step moves a vertex at most a
    falling distance along its total force; then scaled to the grid, each vertex on the free point nearest its place."""
    pos = nprng.random((n, 2))
    ideal = 1 / math.sqrt(n)
    for step in range(STEPS):
        apart = pos[:, None, :] - pos[None, :, :]
        force = (apart * (ideal * ideal / ((apart * apart).sum(-1) + 1e-9))[..., None]).sum(1)
        along = pos[edges[:, 0]] - pos[edges[:, 1]]
        pull = along * (np.sqrt((along * along).sum(-1)) / ideal)[:, None]
        np.add.at(force, edges[:, 0], -pull)
        np.add.at(force, edges[:, 1], pull)
        length = np.sqrt((force * force).sum(-1)) + 1e-12
        reach = 0.1 * (1 - step / STEPS)
        pos += force * (np.minimum(length, reach) / length)[:, None]
    pos = (pos - pos.min(0)) * (size / (pos.max(0) - pos.min(0)).max())
    grid = np.array([[x, y] for x in range(size + 1) for y in range(size + 1)])
    xy = np.zeros((n, 2), dtype=np.int32)
    for v in range(n):
        free = grid[~occupied[grid[:, 0], grid[:, 1]]]
        xy[v] = free[np.argmin(((free - pos[v]) ** 2).sum(1))]
        occupied[xy[v][0], xy[v][1]] = True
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
    occupied = np.zeros((size + 1, size + 1), dtype=bool)
    xy = layout(n, edges, size, nprng, occupied)
    work = 0

    def move(v, candidates):
        """Put v on a candidate (after its own point, first) where its edges cross the fewest, one at random among
        equals, even if no fewer than where it is; the change."""
        nonlocal work
        candidates = candidates[~occupied[candidates[:, 0], candidates[:, 1]]]
        candidates = np.vstack([xy[v][None], candidates]).astype(np.int32)
        work += len(candidates) * max(1, len(near[v])) * len(others[v]) + MOVE
        crossings = count(xy, candidates, near[v], others[v])
        ties = np.flatnonzero(crossings == crossings.min())
        best = int(ties[rng.randrange(len(ties))])
        if best == 0 or crossings[best] > crossings[0]:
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
