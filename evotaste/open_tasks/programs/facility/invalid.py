# Invalid: every customer to its cheapest facility, returned with the cost of serving it (a plausible misreading of
# what to return), so the entries are pairs instead of integers.
def serve(opening, costs, seed):
    out = []
    for j in range(len(costs[0])):
        i = min(range(len(opening)), key=lambda i: costs[i][j])
        out.append([i, costs[i][j]])
    return out
