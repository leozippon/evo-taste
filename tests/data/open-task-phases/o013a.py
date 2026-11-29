# Census open-1, reader pair o013 side a (4B, max-cut/gnp-n100-d6, sample 2: random sides, then flips; readers: a live phase).
import random
import numpy as np

def cut(n: int, edges: list[list[int]], seed: int) -> list[int]:
    random.seed(seed)
    np.random.seed(seed)

    side = [random.randint(0, 1) for _ in range(n)]

    # Build adjacency list with weights
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        adj[v].append((u, w))

    # Greedy improvement: flip vertex if it increases the cut
    improved = True
    max_iters = 100

    for _ in range(max_iters):
        improved = False
        for v in range(n):
            gain = 0
            for neighbor, w in adj[v]:
                if side[v] == side[neighbor]:
                    gain += w
                else:
                    gain -= w
            if gain > 0:
                side[v] = 1 - side[v]
                improved = True
        if not improved:
            break

    return side
