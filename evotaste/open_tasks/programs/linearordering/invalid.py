# Invalid: rows by decreasing row sum, numbered from 1 instead of 0 (a plausible off-by-one), so one index is out of
# range.
def order(matrix, seed):
    n = len(matrix)
    return [i + 1 for i in sorted(range(n), key=lambda i: -sum(matrix[i]))]
