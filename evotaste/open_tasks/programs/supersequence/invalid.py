# Invalid: majority merge, returning the list of letters instead of a string (a plausible misreading of the answer's
# type).
def merge(strings, seed):
    pos = [0] * len(strings)
    out = []
    while True:
        counts = {}
        for s, k in zip(strings, pos):
            if k < len(s):
                counts[s[k]] = counts.get(s[k], 0) + 1
        if not counts:
            return out
        letter = min(counts, key=lambda c: (-counts[c], c))
        out.append(letter)
        pos = [k + 1 if k < len(s) and s[k] == letter else k for s, k in zip(strings, pos)]
