# Standard: first fit decreasing height: the rectangles by decreasing height, each put in the lowest row (shelf) that
# still has room for it, or else on a new row on top, whose height is that of its first (tallest) rectangle.
def place(width, rectangles, seed):
    order = sorted(range(len(rectangles)), key=lambda i: (-rectangles[i][1], i))
    rows = []  # [y, filled width, height]
    corner = [None] * len(rectangles)
    for i in order:
        w, h = rectangles[i]
        for row in rows:
            if row[1] + w <= width:
                corner[i] = [row[1], row[0]]
                row[1] += w
                break
        else:
            y = rows[-1][0] + rows[-1][2] if rows else 0
            rows.append([y, w, h])
            corner[i] = [0, y]
    return corner
