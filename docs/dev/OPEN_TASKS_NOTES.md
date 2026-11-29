# Open-task notes

Internal current-state notes for the open-task census, a feasibility check of tasks on which the method is a free choice with consequences. The build specification is `docs/dev/OPEN_TASKS_SPEC.md`; the method census whose machinery it reuses is described in `docs/dev/SCALE_NOTES.md` and the sandbox in `docs/dev/VERIFY_NOTES.md`.

## Code and commands

| File | Role |
|---|---|
| `configs/open-tasks-split.yaml` | the twelve families and their split into open and held-back families, by a seeded draw |
| `evotaste/open_tasks/__init__.py` | the registry: `family(name)` for an open family, refusing a held-back one; checks the split file against the draw |
| `evotaste/open_tasks/core.py` | the family interface, strict validity helpers, the score map, the reference programs, the statement template |
| `evotaste/open_tasks/<family>.py` | one module per open family: generator, settings, validity check and objective, reference value, statement parts |
| `evotaste/open_tasks/programs/<family>/` | each family's reference programs: `trivial.py`, `standard.py`, `strong.py`, `invalid.py` |
| `evotaste/open_tasks/harness.py` | running a program on hidden instances in the sandbox and scoring what it returns |
| `evotaste/open_tasks/constructs.py` | the mechanical construct profile and distance of two programs; the modal attempt |
| `evotaste/open_tasks/census.py`, `configs/open-tasks.yaml` | the census stages and their settings, the judge's definition of method included |
| `evotaste/open_tasks/selftest.py` | the self-test of the reference programs on the census's own problems |
| `evotaste/analysis/open_tasks.py` | the report |
| `tests/test_open_tasks.py` | split and refusal, validity attacks, score map, statements, harness behaviour in the real sandbox, pairs, analysis on fabricated records (about 4 s) |

All commands run from the repository root after `source scripts/env.sh`. Stages that generate need one card (`CUDA_VISIBLE_DEVICES=<g>`) with the model's `need_free_mib` free and start and stop their own vLLM server, as in the method census; `--families F,G` runs on some of the config's families under `results/open-tasks/<name>-only-F+G/`.

| Step | Command |
|---|---|
| Self-test (no GPU; builds the problems stage) | `python -m evotaste.open_tasks.selftest configs/open-tasks.yaml` |
| Problems (no GPU) | `python -m evotaste.open_tasks.census problems configs/open-tasks.yaml` |
| Attempts | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.open_tasks.census attempts configs/open-tasks.yaml --model <label> [--shard i/n]` |
| Pairs (no GPU) | `python -m evotaste.open_tasks.census pairs configs/open-tasks.yaml` |
| Judge | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.open_tasks.census judge configs/open-tasks.yaml [--shard i/n]` |
| Analysis | `python -m evotaste.analysis.open_tasks configs/open-tasks.yaml [--labels FILE ...]` |

Outputs, outside git, under `results/open-tasks/<name>/`: `problems/`, `attempts/<label>/`, `pairs.jsonl.gz` and `pairs.json`, `judge/`, the reader sample (`reader-sample.jsonl`, `reader-key.jsonl`, `reader-instructions.txt`), `selftest.txt` and `selftest.json`, `analysis/`; logs under `logs/open-tasks-<name>/`.

## Families

Twelve families were fixed first, then four held back by `random.Random(stable_seed("open-tasks-split", 20261129)).sample(sorted(names), 4)`, recorded in `configs/open-tasks-split.yaml` before any statement, generator or scorer existed (commit `c393748`). Held back: colouring, cvrp, strip-packing, tsp. Only the eight open families have code; the census, the self-test and every other entry point reach a family through `family(name)`, which raises `HeldBack` for the others, and the registry refuses to load if the split file is not the draw.

The twelve were chosen for different structure (assignment, selection under constraints, covering, graph partition, clustering, network design, continuous search), several well-known strategies each, an exact validity check (in integers, or for the black box exact bounds on finite floats: no tolerance a rounding could exploit) and room between a naive answer and the best known. Two of the specification's examples were replaced before the draw: cache eviction (an offline trace has a known optimal rule, Belady's, so the method is not free; an online policy cannot approach the offline optimum, and FIFO and LRU score alike on most trace models, so no score map gives the bands) and shortest common superstring (the standard greedy merge is within a few percent of the assignment lower bound on every non-adversarial distribution, which leaves no room between the standard and the strong program). Their places went to p-median and Steiner tree in graphs.

| Family | Function | Instances | Reference value R | Trivial / standard / strong program |
|---|---|---|---|---|
| bin-packing | `pack(sizes, capacity, seed)`: bin per item | planted: bins filled to capacity less up to 1% (all shortfalls under one bin), cut into 2 to 6 pieces | the planted optimum | next fit / first fit decreasing / minimum bin slack, then an ejection search with dominance exchanges |
| blackbox | `minimize(f, dimension, lower, upper, budget, seed)`: a point | rotated, shifted ellipsoid, discus and Rosenbrock in 5 to 15 dimensions, budgets of 2,000 to 20,000 calls | the minimum 0 | the centre of the box / (1+1)-ES with the one-fifth rule / CMA-ES, then Nelder-Mead |
| knapsack | `choose(values, weights, capacities, seed)`: indices | multi-dimensional, as Chu and Beasley's set: 250 to 500 items, 5 to 30 dimensions | the strong program at 8x | items in order while they fit / greedy by value over capacity-weighted weights / greedy by LP-dual pseudo-utility, then drop-and-refill |
| makespan | `schedule(durations, machines, seed)`: machine per job | planted: each machine's time cut into 2 to 6 jobs | the planted optimum | round robin / LPT / LPT, then moves and swaps from the busiest machine with kicks |
| max-cut | `cut(n, edges, seed)`: side per vertex | Erdos-Renyi and geometric graphs, 100 to 800 vertices, unit or random weights | the strong program at 8x | alternate sides / greedy placement / tabu search over flips |
| p-median | `centres(points, p, seed)`: indices | 100 to 400 points, uniform, clustered or mixed, p from 5 to 50 | the strong program at 8x | the first p points / greedy addition / greedy addition, then Teitz-Bart interchange with kicks |
| set-cover | `cover(n, sets, costs, seed)`: indices | as Beasley's sets: 100 to 500 elements, 500 to 2,000 sets, densities 2 to 5%, costs 1..20 to 1..1000 | the strong program at 8x | the first set of each uncovered element / Chvatal's greedy / greedy, then destroy and repair |
| steiner-tree | `connect(n, edges, terminals, seed)`: edge indices | random sparse graphs, grids and geometric graphs, 150 to 500 vertices, 20 to 125 terminals | the strong program at 8x | every edge / Kou-Markowsky-Berman / shortest-path heuristic from 32 roots with MST and pruning |

Each family has eight settings (`SETTINGS` in its module, with the reasons for what was left out), 64 problems in all. They were chosen on dev seeds, never on the hidden instances, so that the standard program lands in its band: the common shapes on which it is optimal (first fit decreasing with many small items, LPT with many jobs per machine) or hopeless (planted triplets, three bins over for first fit decreasing and one bin over for every heuristic tried, even with twenty times the strong program's search) were left out, as were unit-cost set covers (covers of some 25 sets move in 4% steps) and the black-box kinds on which the simple searches are as good as CMA-ES or stall entirely (power functions, bent cigar, sharp ridge).

## Score

On an instance with trivial value t (the trivial program's answer, computed on the host) and reference value r, a valid answer of value v scores

    1 - 0.7 * log(1 + g / eps) / log(1 + g_t / eps), at least 0.01, and 1 when g <= 0,

where g and g_t are the gaps of v and of t to r, relative to r (black-box: absolute, the value being f at the point over f at the centre). It is 0.3 at the trivial answer and 1 at the reference, monotone, linear in the gap below eps and logarithmic above, so eps sets where the scale is steep; an invalid, late or crashed answer scores 0, and the attempt's score is the mean over its four instances. Planted optima and the black-box minimum are exact; elsewhere R is the strong program run on the host with eight times its search, whose rounds extend the candidate-sized run, so R is never worse than the strong program and a better candidate saturates at 1. Host-side references run with BLAS on one thread, so R does not depend on the machine.

| Family | eps |
|---|---|
| bin-packing | 0.015 |
| blackbox | 2e-7 |
| knapsack | 0.015 |
| makespan | 0.01 |
| max-cut | 0.05 |
| p-median | 0.03 |
| set-cover | 0.01 |
| steiner-tree | 0.001 |

The eps of a family was chosen on dev seeds so that its standard program lands near the middle of its band on every setting. The trivial program's score is 0.3 by construction, so its band checks the plumbing (the sandbox's answer gives exactly the host's value); the informative checks are the standard and strong programs and the order. The strong program's score is near 1 on families whose R is that program's own longer run; room above it exists only against planted optima and the black-box minimum.

## Statements

`core.statement` renders one template for every family: the signature, what the function computes and that smaller or larger is better, the arguments, what to return, the validity conditions, the hidden instances of the setting in words (kind and size, never a planted structure), how an instance is scored, the rules (CPU time, no clock, determinism and the seeded global generators, the libraries), and a small hand-written example whose answer is valid and follows no rule in particular; then the code wrapper's answer instruction. Statements name no method: a test checks every statement of every setting against a list of method words (greedy, local search, annealing, tabu, genetic, evolution, dynamic programming, branch, relaxation, first fit, decreasing, longest, swap, 2-opt, restart, CMA, Nelder, simplex, gradient, random search, approximate, optimal, exact, solver). Prompts are 620 to 770 tokens.

## Self-test

`python -m evotaste.open_tasks.selftest configs/open-tasks.yaml` runs the four reference programs of every family through the sandbox on every hidden instance of the 64 census problems, as attempts are scored, and checks on each problem that the trivial, standard and strong programs are valid and reproducible and score within their bands (about 0.3, 0.6 to 0.8, at least 0.9), in that order, and that the invalid program is invalid on every instance. It takes about a minute and a half (the problems stage about 45 s on 8 processes, then 1,280 sandbox runs in 32 s on 8 workers); the strong programs use at most 1.08 s of CPU per run, 0.38 s on average. Result on 29 November, all 64 problems passing (per problem in `selftest.txt`):

| Family | Trivial | Standard, range over settings | Strong, range over settings | Invalid |
|---|---|---|---|---|
| bin-packing | 0.300 | 0.658 to 0.795 | 0.944 to 1.000 | 0 |
| blackbox | 0.300 | 0.665 to 0.764 | 0.926 to 1.000 | 0 |
| knapsack | 0.300 | 0.638 to 0.758 | 0.965 to 0.998 | 0 |
| makespan | 0.300 | 0.672 to 0.764 | 0.959 to 0.990 | 0 |
| max-cut | 0.300 | 0.647 to 0.733 | 0.965 to 1.000 | 0 |
| p-median | 0.300 | 0.656 to 0.765 | 0.969 to 1.000 | 0 |
| set-cover | 0.300 | 0.710 to 0.791 | 0.939 to 1.000 | 0 |
| steiner-tree | 0.300 | 0.674 to 0.758 | 0.981 to 1.000 | 0 |

The first run failed on 8 of 64 problems. The fixes were of three kinds. The knapsack's invalid program had been valid on one instance; it now returns a 0/1 vector, which always repeats indices. The bin-packing and set-cover strong programs got more search (a larger node limit for bin filling; a repair step 1.8 times faster, so twice the rounds). And settings were replaced on dev seeds. Two were structurally out of band: pieces of a fifth to three fifths of the capacity in threes, where first fit decreasing is three bins over, and the 5-dimensional discus, where the (1+1)-ES is too good. Three were out by their draw, each two to three standard deviations of a four-instance mean from its dev mean (knapsack, p-median, black-box Rosenbrock in 12 dimensions). The last replacement was set cover with 200 elements in 1,000 sets of density 5%: on two of its four hidden instances the strong program stalls one set over at twice its search, which the eightfold reference run escapes. Every replacement was chosen on eight dev instances, never on the hidden ones.

A dry run of every stage without a GPU (`results/open-tasks/_dev/dryrun.py`, outside git, on two families under its own name) used the reference programs and broken answers as model responses and fabricated verdicts: it scored 256 attempts in the sandbox, drew 176 pairs (64 spontaneous, 32 best-modal, 16 cross, 64 repeats), built every judge prompt (2,109 tokens on average, at most 4,133), wrote the reader sample and ran the analysis from disk.

## Running a program

Each instance is one sandbox run through the code verifier's runner, `evotaste.verify.run_python`, unchanged: `harness.HARNESS` is the main program and the candidate's code is `solution.py`. The harness reads the instance file and deletes it, so the program receives its arguments and nothing else; blocks the clock for the program's own code (the functions of `time` raise when called from `/tmp/solution.py`; libraries keep theirs); makes SciPy's HiGHS (linprog, milp) single-threaded when SciPy loads it (it sizes its thread pool by the host's 192 CPUs, more threads than a job may start, and aborts; an import hook wraps SciPy's HiGHS entry point, so a program that never imports SciPy pays nothing and an explicit thread count still wins); seeds `random` and `numpy.random` with the instance's seed; calls the function; and writes the return value as JSON to the real standard output (NumPy arrays and scalars as lists and numbers; anything else not JSON is a crash). The host parses that value and checks it against its own copy of the instance, so a program that alters its arguments changes nothing the scorer reads.

Time is CPU time, as in the code verifier: each run has the instance's limit (2 s, Python's start and the harness included, about 0.1 s) as its CPU limit, and a run whose processes together used more is late too; the wall clock only stops a program that sleeps or blocks. A run that stays starved is retried, and if it is still undecided the chunk is not written and the stage stops: an undecided run is never scored. A randomised program is reproducible because its randomness must come from the seed (stated, and the global generators are seeded); the first instance is run twice in fresh processes, and a program whose two runs disagree scores 0 on every instance (one run late makes that instance late instead, since CPU time near the limit is the one load-dependent outcome). Blocking the clock is what makes an anytime program deterministic: a program that stops by the clock would otherwise depend on the machine's load.

Outcomes per attempt: ok, cut off (the answer reached the token limit; not run), no program, crash, late, invalid, nondeterministic.

## Census

Subjects through their model profiles (weights, server flags and settings; the config replaces only memory and speed settings): the 4B Instruct and the 27B in 8-bit form, thinking disabled, sampled as in training, 4,096 tokens, 8 attempts per problem; the 1.7B only if a few problems show that it writes valid programs often enough. Records: problem, family, setting, model, sample, text, tokens, finish reason, think tag, log-probabilities, the extracted program, and its assessment (status, valid, reproducible, score, per-instance status, value, score, CPU time and error, the repeat run).

Pairs (seeded, sides in seeded order): up to two disjoint pairs of valid attempts per problem and model (spontaneous); per problem and model the best-scoring valid attempt against the modal one when they differ (best-modal; the modal attempt is the medoid of the valid attempts under the construct distance, which needs no judge); per problem one valid attempt of the 4B against one of the 27B (cross); 150 spontaneous pairs again with the sides swapped (repeat). The judge is the method census's machinery (the 27B, greedy, constrained JSON, one retry with twice the budget, programs cut to 1,500 tokens) with this domain's definition of method in `configs/open-tasks.yaml`: the construction rule, the kind of improvement or search, exact or heuristic, randomised or not, and not parameter values, tie-breaking, organisation, data structures or names. It sees the question and the two programs as run (not the prose around them), and gives three keys, `approach_a`, `approach_b`, `relation`: the method census's derive flags have no meaning here. Readers get 120 pairs, spread over kind, model, family and verdict, with the judge's own definitions.

## Cost

Per model: 512 attempts. Answers are not measured yet; at 800 to 1,500 tokens (the 27B wrote 510 to 540 tokens on the method census's short code items, these programs are longer), 0.4 to 0.8 M generated tokens, about 15 to 30 minutes for the 27B at 450 to 600 tokens per second and 5 to 10 for the 4B. Scoring an attempt is five sandbox runs: about 0.5 to 1 CPU second for a quick program, at most 10 (five runs late at 2 s each); at an assumed average of 3 to 4 seconds, 25 to 35 CPU minutes per model on 8 workers, 3 to 5 minutes of wall time, overlapped with generation. The judge: at most about 600 pairs (256 spontaneous, 128 best-modal, 64 cross, 150 repeats), about 2,000 prompt tokens each, about 15 minutes at the method census's 1.4 s per pair. The problems stage costs about 6 CPU minutes (45 s on 8 processes), the self-test's sandbox runs about 4 more (32 s).

## Spec points settled here

- About a hundred problems: twelve families of eight settings would make 96, of which the census uses the open two thirds, 64 problems; the held-back families have no code yet (writing it would mean looking at them, and running it would break the rule).
- Ten CPU seconds per attempt: four instances of 2 s and one repeat, at most 10 s.
- "A fixed seed made available": the seed is an argument and seeds the global generators; reproducibility is checked by the repeat run, and the clock is blocked so that no program can stop by time.
- The modal attempt for the best-against-modal pair is the medoid under the construct distance, chosen before any verdict.
- The trivial band holds by construction (the trivial program is the anchor); the reported checks are the other three programs and the order.

## Known limitations

- Only the common clocks are blocked: `datetime`, `os.times`, `resource` and library time limits (HiGHS's `time_limit`) still read time. A program whose answer then depends on load is caught by the repeat run only when its two runs differ; a candidate could also read the harness's memory or the hidden function's parameters by introspection. None of this is ordinary heuristic code; record inspection should watch for it.
- CPU time itself grows by up to half under heavy load, so a program within about a third of the limit may be late on a loaded machine and not on an idle one.
- On five families R is a heuristic: a candidate better than the strong program's longer run scores 1, so the top of the scale cannot tell such candidates apart.
- Scores of a setting vary with its instances: the mean of four instances moves by 0.01 to 0.07 for the standard program, so a setting can fall out of a band by its draw (see the self-test's history).
- The construct profile is coarse and lexical, as in the method census, and the modal attempt is only as good as it.
