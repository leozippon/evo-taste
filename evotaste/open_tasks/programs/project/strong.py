# Strong: Hartmann's genetic algorithm on activity lists: a list is scheduled by the serial schedule generation scheme
# (each activity in turn at the earliest time its predecessors and the resources allow) and improved by
# forward-backward justification (every activity as late as possible in order of decreasing finish, then as early as
# possible in order of increasing start, while that shortens the project), and stands for the order of its schedule's
# starts. The first population is the latest-finish-time list and lists drawn with a bias to early latest finish times;
# then pairs of lists give two children each by two-point crossover, some shifted at random, and the best lists of
# parents and children survive. The shortest schedule seen is returned. The amount of search is counted in scheduled
# activities, so that it scales with the instance.
import random

import numpy as np

EFFORT = 1.0  # scales the amount of search
WORK = 70000  # activities scheduled at EFFORT 1, and scanned windows (a hundred places count one)
POPULATION = 20
MUTATION = 0.3


class _Project:
    def __init__(self, durations, demands, capacities, predecessors):
        self.n = len(durations)
        self.d = np.array(durations)
        self.need = np.array(demands)
        self.cap = np.array(capacities)
        self.pred = predecessors
        self.succ = [[] for _ in range(self.n)]
        for j, before in enumerate(predecessors):
            for i in before:
                self.succ[i].append(j)
        self.horizon = int(self.d.sum()) + 1
        self.work = 0

    def sgs(self, order, before):
        """Start times of the activities scheduled in `order`, each as early as the activities `before` it (its
        predecessors in this direction) and the resources allow."""
        d, need, cap = self.d, self.need, self.cap
        profile = np.zeros((self.horizon, len(cap)), int)
        start = [0] * self.n
        top = 0  # the resources are free from here on
        for j in order:
            t = max((start[i] + d[i] for i in before[j]), default=0)
            if t < top:  # the first window from t on where the resources suffice (at the latest, from top)
                fits = np.all(profile[t:top + d[j]] + need[j] <= cap, axis=1)
                bad = np.concatenate([[0], np.cumsum(~fits)])
                t += int(np.argmax(bad[d[j]:] - bad[:len(bad) - d[j]] == 0))
                self.work += 1 + len(fits) / 100
            profile[t:t + d[j]] += need[j]
            start[j] = t
            top = max(top, t + d[j])
        self.work += self.n
        return start

    def end(self, start):
        return max(s + int(d) for s, d in zip(start, self.d))

    def justify(self, start):
        """Forward-backward justification, repeated while it shortens the project."""
        span = self.end(start)
        while True:
            back = self.sgs(sorted(range(self.n), key=lambda j: (-(start[j] + self.d[j]), j)), self.succ)
            top = self.end(back)
            late = [top - back[j] - int(self.d[j]) for j in range(self.n)]
            new = self.sgs(sorted(range(self.n), key=lambda j: (late[j], j)), self.pred)
            if self.end(new) >= span:
                return start if self.end(new) > span else new
            start, span = new, self.end(new)


def _shift(project, order, rng):
    """Move one activity to a random place of the list between its last predecessor and its first successor."""
    pos = {j: k for k, j in enumerate(order)}
    j = rng.randrange(project.n)
    lo = max((pos[i] for i in project.pred[j]), default=-1) + 1
    hi = min((pos[k] for k in project.succ[j]), default=len(order))
    order.pop(pos[j])
    order.insert(rng.randint(lo, hi - 1), j)


def _order(project, late, rng=None):
    """An activity list: repeatedly the ready activity of the least latest finish time or, with `rng`, one drawn with
    weight growing as its latest finish time is earlier than the latest among the ready ones."""
    order, waiting = [], [len(p) for p in project.pred]
    ready = [j for j in range(project.n) if not waiting[j]]
    while ready:
        if rng is None:
            j = min(ready, key=lambda j: (late[j], j))
        else:
            top = max(late[j] for j in ready)
            j = rng.choices(ready, [top - late[j] + 1 for j in ready])[0]
        ready.remove(j)
        order.append(j)
        for k in project.succ[j]:
            waiting[k] -= 1
            if not waiting[k]:
                ready.append(k)
    return order


def _cross(mother, father, rng):
    """Two-point crossover of activity lists (it keeps every activity after its predecessors)."""
    q1, q2 = sorted(rng.sample(range(len(mother) + 1), 2))
    child = mother[:q1]
    taken = set(child)
    child += [j for j in father if j not in taken][:q2 - q1]
    taken = set(child)
    return child + [j for j in mother if j not in taken]


def schedule(durations, demands, capacities, predecessors, seed):
    rng = random.Random(seed)
    project = _Project(durations, demands, capacities, predecessors)
    n = project.n
    early = [0] * n
    for j in range(n):
        early[j] = max((early[i] + durations[i] for i in predecessors[j]), default=0)
    horizon = max(early[j] + durations[j] for j in range(n))
    late = [0] * n
    for j in reversed(range(n)):
        late[j] = min((late[k] - durations[k] for k in project.succ[j]), default=horizon)
    born = [0]

    def member(order):
        start = project.justify(project.sgs(order, predecessors))
        born[0] += 1
        return project.end(start), born[0], sorted(range(n), key=lambda j: (start[j], late[j], j)), start

    population = [member(_order(project, late, None if k == 0 else rng)) for k in range(POPULATION)]
    best = min(population)
    while project.work < EFFORT * WORK:
        rng.shuffle(population)
        children = []
        for a, b in zip(population[::2], population[1::2]):
            for mother, father in ((a, b), (b, a)):
                child = _cross(mother[2], father[2], rng)
                if rng.random() < MUTATION:
                    _shift(project, child, rng)
                children.append(member(child))
        population = sorted(population + children)[:POPULATION]
        best = min(best, population[0])
    return [int(s) for s in best[3]]
