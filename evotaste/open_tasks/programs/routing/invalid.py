# Invalid: the paths of the fewest roads without their first crossing (a plausible misreading of the path as the
# crossings after the start), so no path starts at its commodity's s.
from collections import deque


def send(n, roads, commodities, seed):
    near = [[] for _ in range(n)]
    for u, v, _, _ in roads:
        near[u].append(v)
        near[v].append(u)
    paths = []
    for s, t, _ in commodities:
        back = {s: s}
        queue = deque([s])
        while t not in back:
            u = queue.popleft()
            for v in near[u]:
                if v not in back:
                    back[v] = u
                    queue.append(v)
        path = [t]
        while path[-1] != s:
            path.append(back[path[-1]])
        paths.append(path[::-1][1:])
    return paths
