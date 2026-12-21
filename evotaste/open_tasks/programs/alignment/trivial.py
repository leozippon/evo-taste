# Trivial: the sequences as they are, each padded with gaps at the end to the length of the longest.
def align(sequences, seed):
    width = max(len(s) for s in sequences)
    return [s + "-" * (width - len(s)) for s in sequences]
