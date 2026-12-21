# Invalid: for every item of the first kind its cheapest partner of the second kind and then of the third, each chosen
# alone (a plausible slip that forgets that every item may be in one triple only), so items repeat.
def match(ab, ac, bc, seed):
    n = len(ab)
    out = []
    for i in range(n):
        j = min(range(n), key=lambda j: ab[i][j])
        k = min(range(n), key=lambda k: ac[i][k] + bc[j][k])
        out.append([i, j, k])
    return out
