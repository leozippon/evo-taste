# Census open-1, reader pair o050 side a (4B, blackbox/ellipsoid-d12-b15000, sample 6: the centre, then random sampling; readers: a live phase).
import numpy as np
from typing import Callable, List

def minimize(f: Callable[[list[float]], float], dimension: int, lower: float, upper: float, budget: int, seed: int) -> list[float]:
    np.random.seed(seed)
    random_state = np.random.RandomState(seed)

    # Initialize the search space
    x = [lower + (upper - lower) * random_state.rand() for _ in range(dimension)]

    # Simple deterministic initial guess: center of the domain
    center = [(lower + upper) / 2.0 for _ in range(dimension)]

    # Use a basic initial point and slowly refine via random sampling
    # Given the structure of the problem (rotated quadratic with zero minimum),
    # and that we don't have access to gradients or function structure,
    # we use a simple random walk with adaptive sampling.

    # We'll use a "random walk" strategy: sample points uniformly at random,
    # and keep the one with lowest function value (but not exceed budget).

    best_x = center[:]  # Start with center
    best_f_val = f(center)

    # We'll do a limited number of random samples
    n_samples = min(budget, 1000)

    for _ in range(n_samples):
        # Sample a new point uniformly in the domain
        point = [lower + (upper - lower) * random_state.rand() for _ in range(dimension)]

        # Evaluate the function
        try:
            y = f(point)
            if y < best_f_val:
                best_f_val = y
                best_x = point[:]
        except:
            # If f raises, skip this sample (but we don't have any use of time)
            pass

    # Return the best point found
    return best_x
