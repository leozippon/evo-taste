# Invalid: rows of rectangles by decreasing height, each in the first row with room, but the room is measured against
# the strip's width plus the rectangle's own (a plausible off-by-one in the fit test), so rows overflow the strip.
def place(width, rectangles, seed):
    order = sorted(range(len(rectangles)), key=lambda i: (-rectangles[i][1], i))
    rows = []  # [y, filled width, height]
    corner = [None] * len(rectangles)
    for i in order:
        w, h = rectangles[i]
        for row in rows:
            if row[1] + w <= width + w:
                corner[i] = [row[1], row[0]]
                row[1] += w
                break
        else:
            y = rows[-1][0] + rows[-1][2] if rows else 0
            rows.append([y, w, h])
            corner[i] = [0, y]
    return corner
