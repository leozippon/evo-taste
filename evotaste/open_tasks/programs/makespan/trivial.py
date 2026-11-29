# Trivial: the jobs dealt to the machines in turn.
def schedule(durations, machines, seed):
    return [i % machines for i in range(len(durations))]
