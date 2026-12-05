# Invalid: customers in the order given, a new route whenever the next one would not fit, each route written with the
# depot at both ends (a plausible misreading of what to return), so the depot appears as a customer.
def routes(points, demands, capacity, seed):
    out, route, load = [], [0], 0
    for c in range(1, len(points)):
        if load + demands[c] > capacity:
            out.append(route + [0])
            route, load = [0], 0
        route.append(c)
        load += demands[c]
    out.append(route + [0])
    return out
