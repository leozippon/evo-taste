# Census open-1, reader pair o026 side a (27B, makespan/n120-m30, sample 7: LPT, then best single-job moves from the busiest machine; readers: inert).
def schedule(durations: list[int], machines: int, seed: int) -> list[int]:
    n = len(durations)
    if n == 0:
        return []

    # Sort job indices by duration in descending order
    job_indices = sorted(range(n), key=lambda i: durations[i], reverse=True)

    # Initial assignment using LPT (Longest Processing Time first)
    load = [0] * machines
    assignment = [0] * n

    for idx in job_indices:
        min_load = min(load)
        min_machine = load.index(min_load)
        assignment[idx] = min_machine
        load[min_machine] += durations[idx]

    current_makespan = max(load)

    # Local search to improve makespan
    improved = True
    # Limit the number of iterations to be safe, though convergence is expected
    while improved:
        improved = False
        max_load = max(load)
        max_m = load.index(max_load)

        if max_load == 0:
            break

        best_new_makespan = current_makespan
        best_job = -1
        best_dest = -1

        # Try moving each job from the currently busiest machine
        for j in range(n):
            if assignment[j] != max_m:
                continue
            dur = durations[j]
            new_source_load = load[max_m] - dur

            for m in range(machines):
                if m == max_m:
                    continue
                new_dest_load = load[m] + dur

                # Calculate new makespan
                # We can create a temporary load list or just compute the max
                # Since the size is small, copying the list is fine
                new_loads = load[:]
                new_loads[max_m] = new_source_load
                new_loads[m] = new_dest_load
                new_ms = max(new_loads)

                if new_ms < best_new_makespan:
                    best_new_makespan = new_ms
                    best_job = j
                    best_dest = m
                    # We don't break here because we want to find the absolute best move in this pass
        # Apply the best move if it improved the makespan
        if best_job != -1:
            job = best_job
            dest = best_dest
            source = max_m
            dur = durations[job]

            assignment[job] = dest
            load[source] -= dur
            load[dest] += dur
            current_makespan = best_new_makespan
            improved = True

    return assignment
