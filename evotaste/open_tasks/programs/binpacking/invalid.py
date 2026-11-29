# Invalid: first fit decreasing that forgets to map the sorted items back to their positions, so the bin numbers are
# given in sorted order (a plausible bug); the packing it returns overfills bins.
def pack(sizes, capacity, seed):
    ordered = sorted(sizes, reverse=True)
    loads, bins = [], []
    for s in ordered:
        for b, load in enumerate(loads):
            if load + s <= capacity:
                loads[b] += s
                bins.append(b)
                break
        else:
            loads.append(s)
            bins.append(len(loads) - 1)
    return bins
