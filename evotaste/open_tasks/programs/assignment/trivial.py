# Trivial: each job in turn to the agent with room for it where it needs the least resource.
def assign(costs, resources, capacities, seed):
    left = list(capacities)
    agent = []
    for j in range(len(costs[0])):
        fits = [i for i in range(len(left)) if resources[i][j] <= left[i]]
        i = min(fits, key=lambda i: resources[i][j]) if fits else 0
        left[i] -= resources[i][j]
        agent.append(i)
    return agent
