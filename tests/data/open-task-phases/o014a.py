# Census open-1, reader pair o014 side a (4B, makespan/n19-m5, sample 4: round robin; readers: no improvement phase).
import random
import numpy as np

def schedule(durations: list[int], machines: int, seed: int) -> list[int]:
    # Seed the random generators with the provided seed
    random.seed(seed)
    np.random.seed(seed)

    # Simple round-robin assignment: job i goes to machine i % machines
    return [i % machines for i in range(len(durations))]
