# Standard: best insertion: the rows taken in turn, each inserted into the order built so far at the position where it
# adds the most.
def order(matrix, seed):
    s = []
    for x in range(len(matrix)):
        # inserting x at position k adds the entries of the rows before it in its column and of those after it in
        # its row
        cur = sum(matrix[x][y] for y in s)
        best, at = cur, 0
        for k, y in enumerate(s):
            cur += matrix[y][x] - matrix[x][y]
            if cur > best:
                best, at = cur, k + 1
        s.insert(at, x)
    return s
