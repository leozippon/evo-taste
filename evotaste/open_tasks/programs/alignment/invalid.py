# Invalid: the sequences as they are, without padding (a plausible slip that forgets that the rows must have the same
# length), so rows of different lengths.
def align(sequences, seed):
    return list(sequences)
