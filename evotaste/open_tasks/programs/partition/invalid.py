# Invalid: the vertices dealt to the parts in turn, with the parts numbered from 1 (a plausible off-by-one), so one
# part number is out of range.
def partition(n, edges, k, capacity, seed):
    return [v % k + 1 for v in range(n)]
