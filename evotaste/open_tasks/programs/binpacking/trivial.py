# Trivial: items in the given order, a new bin whenever the next item does not fit in the current one.
def pack(sizes, capacity, seed):
    bins, current, load = [], 0, 0
    for s in sizes:
        if load + s > capacity:
            current, load = current + 1, 0
        bins.append(current)
        load += s
    return bins
