# Trivial: the rectangles in the order given, left to right in rows: a new row starts on top of the tallest rectangle
# of the current row whenever the next rectangle does not fit beside the last.
def place(width, rectangles, seed):
    corner, x, y, top = [], 0, 0, 0
    for w, h in rectangles:
        if x + w > width:
            x, y = 0, top
        corner.append([x, y])
        x += w
        top = max(top, y + h)
    return corner
