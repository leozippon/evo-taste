# Standard: the empty cells row by row, each filled with the smallest symbol not yet in its row or its column, if any.
def fill(grid, seed):
    n = len(grid)
    out = [list(row) for row in grid]
    in_row = [set(s for s in row if s >= 0) for row in out]
    in_col = [set(out[r][c] for r in range(n) if out[r][c] >= 0) for c in range(n)]
    for r in range(n):
        for c in range(n):
            if out[r][c] < 0:
                free = [s for s in range(n) if s not in in_row[r] and s not in in_col[c]]
                if free:
                    out[r][c] = free[0]
                    in_row[r].add(free[0])
                    in_col[c].add(free[0])
    return out
