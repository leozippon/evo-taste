# Strong: the row-by-row filling (each empty cell the smallest symbol free in its row and column), then a tabu search:
# a move puts a symbol into a random empty cell and empties the filled cells (not given ones) that hold that symbol in
# the same row or column, so it fills one cell more, as many, or one fewer; the symbol chosen is the one that empties
# the fewest, among those not taken out of that cell in the last 5 to 15 moves (unless it gives the most cells seen),
# ties broken at random. The grid with the most cells filled seen is returned; the search stops when every cell is
# filled. The amount of search is counted in symbols weighed, n per move.
import random

EFFORT = 1.0  # scales the amount of search
WORK = 4000000  # symbols weighed at EFFORT 1


def fill(grid, seed):
    rng = random.Random(seed)
    n = len(grid)
    out = [list(row) for row in grid]
    given = [[s >= 0 for s in row] for row in grid]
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
    row_at = [[-1] * n for _ in range(n)]  # row_at[r][s]: the column of symbol s in row r, or -1
    col_at = [[-1] * n for _ in range(n)]  # col_at[c][s]: the row of symbol s in column c, or -1
    empty, where = [], {}
    for r in range(n):
        for c in range(n):
            s = out[r][c]
            if s >= 0:
                row_at[r][s], col_at[c][s] = c, r
            else:
                where[(r, c)] = len(empty)
                empty.append((r, c))
    best, best_empty = [list(row) for row in out], len(empty)
    tabu = {}
    work, step = 0, 0

    def clear(r, c):
        s = out[r][c]
        out[r][c] = -1
        row_at[r][s] = col_at[c][s] = -1
        where[(r, c)] = len(empty)
        empty.append((r, c))
        tabu[(r, c, s)] = step + rng.randint(5, 15)

    while empty and work < EFFORT * WORK:
        step += 1
        work += n
        r, c = empty[rng.randrange(len(empty))]
        choice, fewest = [], 3
        for s in range(n):
            a, b = row_at[r][s], col_at[c][s]
            if (a >= 0 and given[r][a]) or (b >= 0 and given[b][c]):
                continue
            lost = (a >= 0) + (b >= 0)
            if tabu.get((r, c, s), 0) > step and len(empty) - 1 + lost >= best_empty:
                continue
            if lost < fewest:
                choice, fewest = [s], lost
            elif lost == fewest:
                choice.append(s)
        if not choice:
            continue
        s = rng.choice(choice)
        a, b = row_at[r][s], col_at[c][s]
        if a >= 0:
            clear(r, a)
        if b >= 0 and (b, c) != (r, a):
            clear(b, c)
        i = where.pop((r, c))
        last = empty.pop()
        if last != (r, c):
            empty[i] = last
            where[last] = i
        out[r][c] = s
        row_at[r][s], col_at[c][s] = c, r
        if len(empty) < best_empty:
            best, best_empty = [list(row) for row in out], len(empty)
    return best
