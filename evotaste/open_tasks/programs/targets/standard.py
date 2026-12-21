# Standard: the elimination of Cordasco, Gargano and Rescigno, with costs. Vertices are taken out of the graph one at a
# time, each still needing some number of active neighbours (its threshold at first): a vertex that needs none is
# taken out and counts as active for its neighbours; else a vertex with fewer neighbours left than it needs must start,
# and counts as active for its neighbours; else the vertex with the largest cost * need / (left * (left + 1)) is taken
# out, to be made active later by the neighbours it keeps.
import heapq


def start(n, edges, thresholds, costs, seed):
    nb = [set() for _ in range(n)]
    for u, v in edges:
        nb[u].add(v)
        nb[v].add(u)
    need = list(thresholds)
    left = [len(x) for x in nb]
    gone = [False] * n
    chosen = []
    ready, short, heap = [], [], []
    version = [0] * n

    def file(v):
        if need[v] == 0:
            ready.append(v)
        elif left[v] < need[v]:
            short.append(v)
        else:
            version[v] += 1
            heapq.heappush(heap, (-costs[v] * need[v] / (left[v] * (left[v] + 1)), v, version[v]))

    for v in range(n):
        file(v)
    while True:
        v = None
        while ready and v is None:
            v = ready.pop()
            v = None if gone[v] else v
        helps = v is not None
        while short and v is None:
            v = short.pop()
            v = None if gone[v] or need[v] == 0 or left[v] >= need[v] else v
            if v is not None:
                chosen.append(v)
                helps = True
        while heap and v is None:
            _, v, mark = heapq.heappop(heap)
            v = None if gone[v] or mark != version[v] or need[v] == 0 or left[v] < need[v] else v
        if v is None:
            break
        gone[v] = True
        for u in nb[v]:
            nb[u].discard(v)
            left[u] -= 1
            if helps and need[u] > 0:
                need[u] -= 1
            file(u)
    return chosen
