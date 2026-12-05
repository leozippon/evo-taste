# Standard: the consensus string: at each position the letter most of the strings have there (the first such letter of
# the alphabet on a tie).
def closest(strings, alphabet, seed):
    return "".join(max(alphabet, key=lambda a: sum(s[p] == a for s in strings)) for p in range(len(strings[0])))
