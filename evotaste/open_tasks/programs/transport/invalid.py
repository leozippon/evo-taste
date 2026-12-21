# Invalid: every sink served by its cheapest source alone, regardless of what that source has (a plausible misreading
# of the supplies as unlimited), so some source ships more than its supply.
def ship(supplies, demands, costs, fixed, seed):
    amount = [[0] * len(demands) for _ in supplies]
    for j, d in enumerate(demands):
        i = min(range(len(supplies)), key=lambda i: (costs[i][j] + fixed[i][j] / d, i))
        amount[i][j] = d
    return amount
