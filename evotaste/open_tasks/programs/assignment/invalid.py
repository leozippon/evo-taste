# Invalid: each job to the agent where it costs the least, whatever the capacities (a plausible misreading of the
# constraint), which overloads some agent.
def assign(costs, resources, capacities, seed):
    return [min(range(len(costs)), key=lambda i: costs[i][j]) for j in range(len(costs[0]))]
