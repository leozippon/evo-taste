# Trivial: the north-west corner rule: source by source and sink by sink in index order, each route as much as is left.
def ship(supplies, demands, costs, fixed, seed):
    amount = [[0] * len(demands) for _ in supplies]
    left, need = list(supplies), list(demands)
    i = j = 0
    while i < len(left) and j < len(need):
        x = min(left[i], need[j])
        amount[i][j] = x
        left[i] -= x
        need[j] -= x
        if left[i] == 0:
            i += 1
        else:
            j += 1
    return amount
