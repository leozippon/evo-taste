# Trivial: both matrices all 0, so the product is all 0 and every 1 of the matrix is a cell that differs.
def factor(matrix, rank, seed):
    return [[[0] * rank for _ in matrix], [[0] * len(matrix[0]) for _ in range(rank)]]
