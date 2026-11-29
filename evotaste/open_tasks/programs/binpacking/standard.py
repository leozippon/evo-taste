# Standard: first fit decreasing.
def pack(sizes, capacity, seed):
    loads, bins = [], [0] * len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        for b, load in enumerate(loads):
            if load + sizes[i] <= capacity:
                loads[b] += sizes[i]
                bins[i] = b
                break
        else:
            loads.append(sizes[i])
            bins[i] = len(loads) - 1
    return bins
