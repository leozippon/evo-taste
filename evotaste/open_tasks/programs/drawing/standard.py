# Standard: the vertices placed one at a time, most edges first, each on the free point of a lattice of ceil(sqrt(2n))
# by ceil(sqrt(2n)) points over the grid where its edges to the vertices already placed cross the fewest edges among
# those, the nearest to the middle of its placed neighbours among equals.
import math

import numpy as np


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


def draw(n, edges, size, seed):
    edges = np.array(edges).reshape(-1, 2)
    neighbours = [[] for _ in range(n)]
    for u, v in edges:
        neighbours[u].append(v)
        neighbours[v].append(u)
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
    return xy.tolist()
