# Standard: majority merge: repeatedly append the letter that comes next in the most strings (the first such letter
# in alphabetical order on ties), and move on in every string whose next letter it is.
def merge(strings, seed):
    pos = [0] * len(strings)
    out = []
    while True:
        counts = {}
        for s, k in zip(strings, pos):
            if k < len(s):
                counts[s[k]] = counts.get(s[k], 0) + 1
        if not counts:
            return "".join(out)
        letter = min(counts, key=lambda c: (-counts[c], c))
        out.append(letter)
        pos = [k + 1 if k < len(s) and s[k] == letter else k for s, k in zip(strings, pos)]
