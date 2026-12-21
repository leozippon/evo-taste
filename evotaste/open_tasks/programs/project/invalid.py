# Invalid: every activity as soon as its predecessors end, the resources left out (a plausible misreading of the
# capacities as needs of one activity alone), so some resource is overloaded.
def schedule(durations, demands, capacities, predecessors, seed):
    start = []
    for j, before in enumerate(predecessors):
        start.append(max((start[i] + durations[i] for i in before), default=0))
    return start
