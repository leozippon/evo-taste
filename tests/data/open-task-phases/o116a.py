# Census open-1, reader pair o116 side a (27B, knapsack/n250-d30-t50, sample 4: greedy fill, then an addition pass; readers: inert).
import numpy as np

def choose(values: list[int], weights: list[list[int]], capacities: list[int], seed: int) -> list[int]:
    n_items = len(values)
    n_dims = len(capacities)

    if n_items == 0 or n_dims == 0:
        return []

    # Set seed for reproducibility
    np.random.seed(seed)

    values = np.array(values, dtype=np.float64)
    weights = np.array(weights, dtype=np.float64)  # shape (n_items, n_dims)
    capacities = np.array(capacities, dtype=np.float64)

    # Remove items that cannot fit in any dimension
    mask = np.all(weights <= capacities, axis=1)
    if not np.any(mask):
        return []

    values = values[mask]
    weights = weights[mask]
    original_indices = np.where(mask)[0]

    n_items = len(values)
    if n_items == 0:
        return []

    # Compute a score for each item based on value per "constraint slack"
    # We want items that give high value while using little of the scarce dimensions.
    # Use the sum of weighted usage across all dimensions as a cost proxy.
    # score = value / (sum of weights across dims + epsilon)
    total_weight_per_item = np.sum(weights, axis=1)
    epsilon = 1e-8
    scores = values / (total_weight_per_item + epsilon)

    # Greedy: repeatedly pick the best scoring item that still fits.
    remaining_cap = capacities.copy()
    chosen = []
    available = np.ones(n_items, dtype=bool)

    # Sort items by their initial scores to get a good heuristic
    # But since scores change as we consume capacity, let's do a simple greedy
    # by iterating through sorted items and adding if it fits.

    # First approach: sort by value/weight ratio, add if fits
    ratio = values / (np.sum(weights, axis=1) + epsilon)
    order = np.argsort(-ratio)

    for idx in order:
        if not available[idx]:
            continue
        if np.all(weights[idx] <= remaining_cap):
            chosen.append(original_indices[idx])
            remaining_cap -= weights[idx]
            available[idx] = False

    # If greedy didn't pick many, try a local search / improvement
    # Calculate total value
    if not chosen:
        return []

    chosen_np = np.array(chosen)
    # Map back to local indices
    local_to_original_map = {orig: loc for loc, orig in enumerate(original_indices)}
    local_chosen = [local_to_original_map[orig] for orig in chosen]

    # Try to improve by swapping or adding
    # Local search: try to add any remaining item if it fits
    remaining_cap = capacities.copy()
    for j in local_chosen:
        remaining_cap -= weights[j]

    for idx in range(n_items):
        if available[idx]:
            if np.all(weights[idx] <= remaining_cap):
                chosen.append(original_indices[idx])
                remaining_cap -= weights[idx]
                available[idx] = False

    return list(chosen)
