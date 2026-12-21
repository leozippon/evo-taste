# Invalid: the empty cells row by row, each filled with the smallest symbol not yet in its row (a plausible slip that
# forgets the columns), so a symbol repeats in a column.
def fill(grid, seed):
    n = len(grid)
    out = [list(row) for row in grid]
    for r in range(n):
        for c in range(n):
            if out[r][c] < 0:
                out[r][c] = min(s for s in range(n) if s not in out[r])
    return out
