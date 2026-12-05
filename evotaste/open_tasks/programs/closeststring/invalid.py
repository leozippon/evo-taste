# Invalid: the most frequent letter at each position, returned as a list of letters instead of a string (a plausible
# misreading of what to return).
def closest(strings, alphabet, seed):
    return [max(alphabet, key=lambda a: sum(s[p] == a for s in strings)) for p in range(len(strings[0]))]
