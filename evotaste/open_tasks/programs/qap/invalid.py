# Invalid: facilities by decreasing total flow matched to locations by increasing total distance, returned as the
# facility at each location numbered from 1 (a plausible off-by-one), so one index is out of range.
def locate(flow, distance, seed):
    n = len(flow)
    facilities = sorted(range(n), key=lambda i: -sum(flow[i]))
    locations = sorted(range(n), key=lambda k: sum(distance[k]))
    location = [0] * n
    for i, k in zip(facilities, locations):
        location[i] = k + 1
    return location
