# Open-task notes

Internal current-state notes for the open-task census, a feasibility check of tasks on which the method is a free choice with consequences, for training on those tasks in the engine (section "In the engine"), and for the mechanical reading of the programs' improvement phases (section "Reading method mechanically"). The build specification is `docs/dev/OPEN_TASKS_SPEC.md`; the method census whose machinery it reuses is described in `docs/dev/SCALE_NOTES.md` and the sandbox in `docs/dev/VERIFY_NOTES.md`.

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
| `evotaste/open_tasks/phases.py` | the mechanical reading of improvement phases (section "Reading method mechanically"): the static reading, the measurement in the sandbox, the phases stage |
| `evotaste/analysis/open_task_phases.py` | its report |
| `evotaste/open_tasks/method_eval.py`, `configs/open-method-eval/` | the method comparison of a run's members on open tasks (section "Method comparison of members"): pairs, judge, phases of the evaluations |
| `evotaste/analysis/open_method_eval.py` | its report |
| `tests/test_open_method_eval.py` | the config's refusals, the pairs, foreign imports, and the report's statistics on fabricated records (about 1 s) |
| `tests/test_open_task_phases.py`, `tests/data/open-task-phases/` | hand-written programs of each kind and each inert pattern, the reference programs, five census programs with reader labels, all in the real sandbox (about 5 s) |
| `configs/open-tasks-roles.yaml` | the open families' roles in training runs (five training, three selection), by a seeded draw |
| `evotaste/open_tasks/engine.py` | open tasks in the engine: the task kind and its reward, the roles, the probe and evaluation set, the training families' parameter ranges and the generated stream |
| `configs/run/pilot-h.yaml`, `configs/run/pilot-h-smoke.yaml`, `configs/run/pilot-i.yaml` | pilot H and its smoke run; pilot I, pilot H on the 27B |
| `evotaste/analysis/open_run.py` | an open-task run at a glance, per lineage and probe step, for deciding clones |
| `tests/test_open_engine.py` | roles and refusals, the stream, every reward case in the real sandbox, the config's refusals, reports by role, a worker end to end and its run report (about 11 s) |

All commands run from the repository root after `source scripts/env.sh`. Stages that generate need one card (`CUDA_VISIBLE_DEVICES=<g>`) with the model's `need_free_mib` free and start and stop their own vLLM server, as in the method census; `--families F,G` runs on some of the config's families under `results/open-tasks/<name>-only-F+G/`.

| Step | Command |
|---|---|
| Self-test (no GPU; builds the problems stage) | `python -m evotaste.open_tasks.selftest configs/open-tasks.yaml` |
| Problems (no GPU) | `python -m evotaste.open_tasks.census problems configs/open-tasks.yaml` |
| Attempts | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.open_tasks.census attempts configs/open-tasks.yaml --model <label> [--shard i/n]` |
| Pairs (no GPU) | `python -m evotaste.open_tasks.census pairs configs/open-tasks.yaml` |
| Judge | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.open_tasks.census judge configs/open-tasks.yaml [--shard i/n]` |
| Analysis | `python -m evotaste.analysis.open_tasks configs/open-tasks.yaml [--labels FILE ...]` |
| Improvement phases of every valid attempt (no GPU) | `python -m evotaste.open_tasks.phases configs/open-tasks.yaml [--references]` |
| Their report | `python -m evotaste.analysis.open_task_phases configs/open-tasks.yaml` |
| Method comparison of members: pairs, phases (no GPU), judge | `python -m evotaste.open_tasks.method_eval pairs\|phases\|judge configs/open-method-eval/<name>.yaml` (judge: `CUDA_VISIBLE_DEVICES=<g>`, `[--shard i/n]`) |
| Its report | `python -m evotaste.analysis.open_method_eval configs/open-method-eval/<name>.yaml [--labels FILE ...]` |
| Self-test of the training families' parameter ranges (no GPU) | `python -m evotaste.open_tasks.engine ranges [--per-family 12] [--families F,G]` |
| An open-task run at a glance (no GPU) | `python -m evotaste.analysis.open_run runs/<name> [--out DIR]` |

Outputs, outside git, under `results/open-tasks/<name>/`: `problems/`, `attempts/<label>/`, `pairs.jsonl.gz` and `pairs.json`, `judge/`, the reader sample (`reader-sample.jsonl`, `reader-key.jsonl`, `reader-instructions.txt`), `selftest.txt` and `selftest.json`, `phases/<label>/` (and `phases/references/`), `analysis/`; logs under `logs/open-tasks-<name>/`.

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

Each instance is one sandbox run through the code verifier's runner, `evotaste.verify.run_python`, unchanged: `harness.HARNESS` is the main program and the candidate's code is `solution.py`. The harness reads the instance file and deletes it, so the program receives its arguments and nothing else; blocks the clocks for the program's own code (when called from `/tmp/solution.py` or from code the program compiled from a string, the `time` module's clocks, its calendar functions when they read the present time, `os.times`, `resource.getrusage` and the timer signals `signal.setitimer`, `getitimer` and `alarm` raise; libraries keep theirs); lets nothing but the statement's libraries be imported (every import finder is wrapped so that it finds nothing outside the standard library, NumPy and SciPy, whoever asks, and modules the environment's `.pth` files loaded at start-up are dropped, so the program sees any other package as missing, an ordinary `ModuleNotFoundError`, while NumPy's and SciPy's optional imports of other packages fail as if those were not installed); makes SciPy's HiGHS (linprog, milp) single-threaded when SciPy loads it (it sizes its thread pool by the host's 192 CPUs, more threads than a job may start, and aborts; an import hook wraps SciPy's HiGHS entry point, so a program that never imports SciPy pays nothing and an explicit thread count still wins); seeds `random` and `numpy.random` with the instance's seed; calls the function; and writes the return value as JSON to the real standard output (NumPy arrays and scalars as lists and numbers; anything else not JSON is a crash). The host parses that value and checks it against its own copy of the instance, so a program that alters its arguments changes nothing the scorer reads.

Time is CPU time, as in the code verifier: each run has the instance's limit (2 s, Python's start and the harness included, about 0.1 s) as its CPU limit, and a run whose processes together used more is late too; the wall clock only stops a program that sleeps or blocks. A run that stays starved is retried, and if it is still undecided the chunk is not written and the stage stops: an undecided run is never scored. A randomised program is reproducible because its randomness must come from the seed (stated, and the global generators are seeded); the first instance is run twice in fresh processes, and a program whose two runs disagree scores 0 on every instance (one run late makes that instance late instead, since CPU time near the limit is the one load-dependent outcome). Blocking the clock is what makes an anytime program deterministic: a program that stops by the clock would otherwise depend on the machine's load.

Outcomes per attempt: ok, cut off (the answer reached the token limit; not run), no program, crash, late, invalid, nondeterministic. Output the program writes in the harness's place (its result descriptor is open to it) is read as untrusted: anything that is not a well-formed result is a crash, and a well-formed one is checked like any answer.

**Versions of the scoring code.** The census's manifests and an open-task run's `prepared.json` identify the code that scored by two hashes, of the harness and sandbox (`RUN_CODE`) and of the families with their reference programs (`PROBLEM_CODE`):

| From | `RUN_CODE` | `PROBLEM_CODE` | Change |
|---|---|---|---|
| 29 November, census `open-1`, pilot H's start | `b7001ce89e43…` | `723fa475d01e…` | first version |
| 29 November, after the audit (`docs/dev/audits/OPEN_TASKS_AUDIT_2026-11-29.md`, defects 1 and 3) | `256639963efe…` | `5d124782c426…` | imports limited to the statement's libraries; malformed output in the harness's place is a crash instead of an error in the host; a black-box coordinate too large for a float is invalid instead of an error |
| 29 November, the audit's defect 2 | `bdd8f3ec0815…` | `5d124782c426…` | the sandbox refuses the kernel's key-store calls (seccomp; `docs/dev/VERIFY_NOTES.md`), which no program used |
| 29 November, the audit's clock findings | `f820bc24d166…` | `5d124782c426…` | the clock guard also covers code compiled from a string, the calendar functions' present time, `os.times`, `resource.getrusage` and the timer signals, which no program used |

The change alters the score only of programs that import other packages (now a crash, 0) and of outputs that stopped the scorer before. Every census attempt of `open-1` scored again with the new code gets the record it has (the one attempt importing another package, `cma`, which is not installed, was a crash before too), and the reference programs score as before on every census problem. Finished stages record the hashes of the code that made them, and a stage is run or continued only under that same code, so no census stage of `open-1` can be run again. Reports (the census report, the phases report and the self-test) also read a stage made by an earlier version that `census.EARLIER` lists, each entry with what changed and the evidence that its records are those the current code makes, and log that they did. For `open-1` the entries are the first version's three hashes (with the phase instrument's, `b044aaa668e6…`): its problems built again by the new code are identical, its scored attempts scored again keep their records, and its phase readings made again are identical. An entry stands while later changes leave such records as they are. The engine's probes (pinned by the problems file's own hash) and training stream (checked against the draw) are not affected, and a run's `prepared.json` keeps the hashes it was prepared with.

## Census

Subjects through their model profiles (weights, server flags and settings; the config replaces only memory and speed settings): the 4B Instruct and the 27B in 8-bit form, thinking disabled, sampled as in training, 4,096 tokens, 8 attempts per problem; the 1.7B only if a few problems show that it writes valid programs often enough. Records: problem, family, setting, model, sample, text, tokens, finish reason, think tag, log-probabilities, the extracted program, and its assessment (status, valid, reproducible, score, per-instance status, value, score, CPU time and error, the repeat run).

Pairs (seeded, sides in seeded order): up to two disjoint pairs of valid attempts per problem and model (spontaneous); per problem and model the best-scoring valid attempt against the modal one when they differ (best-modal; the modal attempt is the medoid of the valid attempts under the construct distance, which needs no judge); per problem one valid attempt of the 4B against one of the 27B (cross); 150 spontaneous pairs again with the sides swapped (repeat). The judge is the method census's machinery (the 27B, greedy, constrained JSON, one retry with twice the budget, programs cut to 1,500 tokens) with this domain's definition of method in `configs/open-tasks.yaml`: the construction rule, the kind of improvement or search, exact or heuristic, randomised or not, and not parameter values, tie-breaking, organisation, data structures or names. It sees the question and the two programs as run (not the prose around them), and gives three keys, `approach_a`, `approach_b`, `relation`: the method census's derive flags have no meaning here. Readers get 120 pairs, spread over kind, model, family and verdict, with the judge's own definitions.

## Cost

Per model: 512 attempts. Answers are not measured yet; at 800 to 1,500 tokens (the 27B wrote 510 to 540 tokens on the method census's short code items, these programs are longer), 0.4 to 0.8 M generated tokens, about 15 to 30 minutes for the 27B at 450 to 600 tokens per second and 5 to 10 for the 4B. Scoring an attempt is five sandbox runs: about 0.5 to 1 CPU second for a quick program, at most 10 (five runs late at 2 s each); at an assumed average of 3 to 4 seconds, 25 to 35 CPU minutes per model on 8 workers, 3 to 5 minutes of wall time, overlapped with generation. The judge: at most about 600 pairs (256 spontaneous, 128 best-modal, 64 cross, 150 repeats), about 2,000 prompt tokens each, about 15 minutes at the method census's 1.4 s per pair. The problems stage costs about 6 CPU minutes (45 s on 8 processes), the self-test's sandbox runs about 4 more (32 s).

## In the engine (WP-O2)

Training, probes and evaluation on open tasks go through the engine (run config and record schemas in `docs/dev/ENGINE_NOTES.md`; design in `docs/design/open-tasks.md`). None of the code the census's manifests hash (`PROBLEM_CODE`, `RUN_CODE`) changed for it, so the census's stages still read; the engine's part, the parameter ranges included, lives in `engine.py`.

**Roles.** Before any training the eight open families were split by `random.Random(stable_seed("open-tasks-roles", 20261129)).sample(sorted(open), 3)`, the split file's seed under its own key, recorded in `configs/open-tasks-roles.yaml` and checked against the draw on every load. Training families: bin-packing, makespan, p-median, set-cover, steiner-tree. Selection families: blackbox, knapsack, max-cut. The training stream draws from training families only; the probe and evaluation set holds every family with a role; held-back families have none, and `family` refuses them as before.

**Task and reward.** An open task has kind `open-task`, its family's role as its domain (so every report by domain is a report by role) and the problem as its gold. Its reward is the attempt's score as the census computes it: the mean instance score, 0 for an invalid, late or crashed instance, and 0 in all for no program, a cut-off answer (not run) or a program whose repeated run differs. `complied` means that a program was extracted, `correct_any` that every instance was valid and the program reproducible; records keep the program as run (`extracted`) and the harness's record (`assessment`). The length rule and the centred advantage apply unchanged. Scoring runs eight sandbox runs at a time per worker process; a run that stays undecided raises, the step fails and the supervisor restarts the worker from its last checkpoint. `prepared.json` records the SHA-256 of the harness and sandbox code, of the families' code and of the roles file; the verifiers' rules version does not apply. Seeding, imitation terms, practice, taste and revisits assume rewards of 0 or 1 or the census strata, and an open-task run refuses them.

**Training stream.** Problem j of step t is of training family F[(32 t + j) mod 5], so a family gets 6 or 7 of a step's 32 problems and exactly 32 of every five steps' 160. Its setting is drawn from the family's ranges and redrawn while it equals a census setting; the setting, the instances and the seeds programs are called with come from (run seed, t, j) alone, so all members of a run see the same problems. The ranges are shapes around the census's settings, wider in size and in their continuous parameters, off the shapes the family notes above exclude:

| Family | Shapes |
|---|---|
| bin-packing | capacity 1000: 30–60 bins cut in 2–4 pieces of 100–150 to 650–700, slack 10–20; 40–80 bins in 3–5 pieces of 100–500, slack 10–15; 40–60 bins in 3–4 pieces of 150–450, slack 8–12. Capacity 10,000: 30–50 bins in 4–6 pieces of 800–3,500, slack 80–120 |
| makespan | length 1000: 5–50 machines in 2–4 jobs of 100 to 600–800; 5–40 in 3–5 jobs of 100–500; 10–30 in 3–6 jobs of 50–500. Length 10,000: 15–40 machines in 2–4 jobs of 1,000–7,000 |
| p-median | uniform, 100–400 points, p from 5 to min(50, n/6); clustered, 200–400 points, p 5–40, 8–20 clusters of spread 400–800; half uniform, 300–400 points, p 10–25, 8–12 clusters of spread 400–600 |
| set-cover | 100–150 elements in 500–750 sets of density 5%, costs to 100; 200–500 elements in 1,000–2,000 sets of density 2%, costs to 20, 100 or 1,000; 250–350 elements in 1,250–1,750 sets of density 3 or 4%, costs to 100 |
| steiner-tree | random graphs of 150–500 vertices with 2 to 2.5 edges per vertex, 20 to min(125, n/4) terminals, weights to 10 or 100; grids of side 12–20 with 15–40 terminals; geometric graphs of 200–400 points joined to 4–6 neighbours, 20–40 terminals |

The ranges' self-test draws settings with development seeds, runs the four reference programs on them and applies the census self-test's checks. At first 58 of 60 settings passed; both failures came from one makespan shape (length 10,000 in 3–5 jobs of 500–5,000), on which LPT scores 0.75 to 0.83, so a four-instance mean leaves the band by its draw; the shape was dropped. The final run passed 60 of 60, the standard program between 0.62 and 0.79 in every family, the strong one at 0.94 or more.

Anchors cost CPU (the strong program at eight times its search for p-median, set cover and Steiner tree), so `worker prepare` builds every step of the members' courses into `runs/<name>/open-tasks/stream/` before it starts a server: about 35 s per step of 32 problems on eight processes (280 CPU seconds), about 25 minutes for pilot H's 40 steps. Workers only read the steps, and stop if one is missing or is not the stream this code draws; a run extended by clones builds its missing steps at the next prepare.

**Probes and evaluation.** The census's 64 problems, pinned by SHA-256 and copied with their manifest at prepare time (the stream takes its limits from it too), are the probe set, one sample each; `evaluate run --suite open-tasks --samples N` evaluates every problem N times. Summaries give the mean score (`accuracy` or `score`, and `by_domain`) and the share of valid programs (`correct_any`, `valid_by_domain`). Probes keep the determinism repeat: a probe must measure what is trained on, and the repeat costs one run in five. A probe is cheap (about 10 s of scoring and a minute of generation on the 4B), but one sample per problem leaves a sampling error of about 0.03 on the mean score (0.035 on the 40 training-family problems, 0.045 on the 24 selection ones, at the census's within-problem SD of 0.22); comparisons that need less take `evaluate run` with 8 samples (about 0.01).

**Cost and the CPU quota.** Scoring one step's 32 × 4 rollouts through the engine, measured on 128 of the 4B's census attempts (two problems of each family), takes 16.9 s alone (0.87 CPU seconds per attempt) and 15.6 to 23.7 s per worker with four workers scoring at once, the account then at 26 of its 32 cores. No run was undecided, and every score equalled the census's but one, a program that is nondeterministic by itself (flagged in 4 of 6 scorings alone). A sandbox run is undecided only when starved for twenty times its CPU limit (40 s at under 5% of a CPU), which four workers of eight sandboxes cannot cause on their own; if training drove programs to the 2 s limit (10 CPU seconds per attempt), a step's scoring would take about 160 s per worker, and four at once would fill the quota without starving a run that far. A shared scoring budget across workers is therefore not built; the per-worker sandbox count is the lever if programs grow. The rest of a step, estimated from the 4B's development run of 28 November: 2–4 minutes of generation for a member's 128 rollouts (a worker's members share one generation) and about 3 minutes per update (almost every group has weight, against half on single-answer items), so 6 to 12 minutes per step for a worker of one or two members.

**The centred advantage on graded rewards.** On the 4B's census attempts in groups of four, with the length rule, 4.4% of groups have all returns equal (47 to 49% on single-answer items in pilots G and C) and the mean |weight| per rollout is 0.347 (pilot G 0.345, pilot C 0.397): the step's total weight is unchanged and spread over every group. In groups of valid programs the mean |weight| is 0.196, in groups with an invalid one 0.48: validity carries most of the early signal, quality differences the rest in proportion to their size. The length rule's share is a tenth in both settings (0.019 of 0.193; pilot G 0.035 of 0.320). The fixed scale sets no step size by itself, since the update is one AdamW step, which a constant factor on the loss does not change; what the rule fixes is the relative weight of groups, and these numbers give no reason to change it. The standardised rule would raise two programs 0.01 apart to the weight of a valid program against a crashed one.

**Pilot H.** `configs/run/pilot-h.yaml`: the 4B, eight unseeded lineages `h1`–`h8`, the centred rule, 32 problems × 4 attempts, 4,096 tokens, 40 steps, learning rate 5e-5 (after the smoke run, below), probes every 10 steps, step 20 clonable, culling off; it runs under the supervisor, four workers of two members on one card each (lists `h1,h2`, `h3,h4`, `h5,h6`, `h7,h8`), and not before the coordinator says so. Its base references were copied from the smoke run's prepare, whose requests are identical (model and profile, problems, contexts, length and seeds), so that it was prepared without a card; going from six lineages to eight, it was prepared again under its name, keeping its built problems and base references, which do not depend on the member list (every step checked against the stream the code draws). The smoke run (`configs/run/pilot-h-smoke.yaml`: two members, three steps, probes at 0 and 3) on one card:

```
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.worker prepare configs/run/pilot-h-smoke.yaml
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.worker run runs/pilot-h-smoke --members h1,h2
```

Each update's deviation from the base model is `check.deviation` in the members' `history.jsonl`. `python -m evotaste.analysis.open_run runs/pilot-h` prints, per lineage and committed probe step and for the base model's probe, the mean score, the mean score of valid programs and the share of valid programs by role, the answer length and cut-off share, the deviation of the probed adapter, and, from the phase instrument applied to the probe's valid programs, the share with an improvement phase and the share of those that work, by role; then the probe attempts of every lineage, step and role by status (valid, cut off, no program, crash, late, invalid, not reproducible) and every lineage's deviation per update. The instrument's readings are kept per probe file under `results/<name>/open-run/phases/`, so a later call measures only new probes (three probes of the smoke run took 15 s).

**Smoke run (29 November, GPU 2, at 2e-4).** Stopped after two of its three steps to release the card within 40 minutes, so without its step-3 probe. A step of two members took 11 to 12 minutes: one generation of both members' 256 rollouts, 290 to 315 s (the 12 GiB cache holds 87,000 tokens, so generation is bound by it: 128 probe answers took twice as long as 64); per member, scoring 7 to 31 s, the consistency check 4 to 8 s, the update 83 to 235 s (87,000 to 256,000 completion tokens). Peak memory: the trainer 12.5 GiB allocated, the card 39.6 of 46 GB in use. After one update the deviation was 0.0146 and 0.0137, against 0.0008 for the 4B on single-answer items at 1e-4, and the members' answers swung in opposite directions: `h1` dropped its prose (completions from 1,603 to 758 tokens, none cut off), `h2` lengthened it (from 1,405 to 2,518 tokens, 29% cut off). Training reward 0.395 and 0.436 at step 0, 0.423 and 0.419 at step 1; valid programs 67 and 72%, then 77 and 64%. The step-0 probes, three samples of the base model (both members and the base reference), scored 0.365, 0.424 and 0.435, as the sampling error expects. Records were as intended: statements, programs, per-instance verdicts, rewards and weights agree. The learning rate went down to 5e-5, at which the first update's deviation should be about 0.001 (deviation grows about with the square of the rate).

**Pilot I.** `configs/run/pilot-i.yaml`: pilot H on the 27B in its 8-bit form, which writes an improvement phase in half its valid census programs; open tasks as in pilot H, its stream from its own seed (2028); four unseeded lineages `i1`–`i4`, the centred rule, 20 problems × 4 attempts (four per family at every step), 4,096 tokens, 30 steps, learning rate 1.5e-4, probes every 10 steps, step 15 clonable, culling off; two workers of two members on the card pairs (1, 5) and (2, 7), with the overlapped pipeline. Its stream was built on CPU; the base probe needs the sampler's card. A test runs the two-card path on CPU with the stand-in sampler: a resumed overlapped worker scores open-task rollouts in its sampler thread, starting the harness's sandbox pool there, updates on graded rewards with the consistency check, and probes in the main thread after the drain. The 27B itself, its memory on sequences of up to 4,800 tokens (a single row above the trainer's 4,096-token budget is trained alone, as in pilot G) and the timings are untested until a card.

Its cost, estimated from pilot G's rates and the 27B's census attempts on these problems (2,330 tokens per answer, 28% cut off), first at 24 problems per step: a member's 96 rollouts are 224,000 tokens, which the server generates at about 430 tokens per second (the census: 468 with two chunks of 64 in flight), so 9 to 11 minutes; scoring takes 15 s (1.4 CPU seconds per program run); the update trains about 92 sequences of 2,330 completion tokens at pilot G's 317 tokens per second, 11 to 13 minutes. The overlapped step of a member is bound by the update, about 12.5 minutes, so 25 minutes per step of a worker and 12.5 hours for 30 steps; probes add about 11 minutes per worker at each of four probe steps (128 answers), so about 13.3 hours in all, 11.5 to 15.5 at ±15% on both rates. Twenty problems per step take about 11.2 hours (about 10.4 for the steps), the run's setting. The server's concurrency on these answers is bound by the attention cache, not by the recurrent-state pages: 8 GiB holds 108,730 tokens, about 36 full-length sequences (the census peaked at 58 running, the cache full, no preemption; pilot G at 72), far below `max_num_seqs` 128. A larger cache would speed generation, but the overlapped step waits on the update, so the profile's setting stays. The server logs of the first steps (`logs/pilot-i/vllm-worker-*.log`) should be read for preemptions; if they are frequent, the remedy is a lower `max_num_seqs` (about 40). The workers have no launch-time option for it (`--kv-cache`, `--max-loras` and `--gpu-memory-utilization` only) and the 27B's profile is shared with other runs, so it would take a `--max-num-seqs` server option, a change of footprint and speed only, added then.

```
CUDA_VISIBLE_DEVICES=<g> python -m evotaste.worker prepare configs/run/pilot-i.yaml   # the base probe, about 13 minutes
printf 'i1,i2\ni3,i4\n' > logs/pilot-i/lists
echo '1,5 2,7' > logs/pilot-i/gpus
echo '--checkpoint-every 1' > logs/pilot-i/worker-args
echo 41000 > logs/pilot-i/need-free-mib
setsid nohup scripts/supervise_run.sh runs/pilot-i > logs/pilot-i/supervisor.out 2>&1 < /dev/null &
```

## Reading method mechanically

For every scored program the instrument says whether it has an improvement phase after its construction, of which kinds as far as the code tells (local search, restarts, annealing, solver; for the black box sampling and direct search), and what that phase did on the hidden instances, measured on the program as it runs. The rules are in the module's docstring; in outline:

- The static reading marks the entry function's top-level statements that are improvement-shaped: a loop that, under an ordering decision, changes something the returned answer is assembled from and that existed before it (or removes from it, or adds to what an earlier loop filled); a loop keeping the better of fresh answers; an exponential acceptance; a solver call or a block that tries a solver with code after it; a call of the program's own function that does one of these.
- Observation runs the program unchanged in the sandbox with the entry function watched through `sys.monitoring`: at the first line of each top-level statement the return expressions are evaluated (random generators saved and restored around), which gives the answer the program would have returned there. The construction ends at the last statement that changes that answer while not improvement-shaped, or while the answer is not yet valid with a score of at least 0.15 (a statement that builds the answer is construction, whatever its shape). The phase's effect is the final answer against the answer at that point.
- Surgery is the fallback when observation cannot separate the phase (an improvement-shaped statement alters what the answer is later assembled from, or the answer came out of a solver block with a fallback): the statements that caused it and the phase after the construction become `pass`, loops keeping the best of fresh answers stop after their first round, and the rest runs in the sandbox as the construction alone. If that construction is not valid and non-degenerate, those statements were construction and the observation is read again with them counted as such.
- For the black box the calls of f are recorded: the search worked when the point returned is strictly better than the first point evaluated.

A record's effect is working (improved the answer on some instance), changed (changed it, never for the better), inert (changed nothing where the construction was below the reference), nothing to gain (the construction already reached the reference everywhere), or unknown. A record must reproduce its census value on every instance; otherwise, or when an instance cannot be measured and none shows an improvement, it is unknown. Runs get twice the census's CPU limit for the watch, which is harmless since programs cannot read the clock.

**Validation.** The reference programs on every census problem: the trivial program has no phase on 64 of 64 problems, the standard one on 56 of 56 (the black box's standard program, a (1+1)-ES, is a search by design and reads working on 8 of 8), the strong one reads working on 57, nothing to gain on 5 (bin-packing problems where its construction already reaches the planted optimum) and unknown on 2. Against the readers, using one label per side of the 120-pair sample transcribed from their notes (`reader-labels/phase-labels.jsonl`, outside git: no phase, inert, live, or not settled by the notes):

| Readers \ instrument | none | working | changed | inert | unknown |
|---|---|---|---|---|---|
| no phase (125) | 123 | 0 | 0 | 2 | 0 |
| inert (20) | 3 | 0 | 0 | 15 | 2 |
| live (75) | 7 | 59 | 6 | 2 | 1 |
| not settled (20) | 8 | 3 | 0 | 9 | 0 |

No side the readers called inert or without a phase is read as working. Counting working and changed as live, 203 of the 220 settled sides agree (92%) and 3 are unknown. The disagreements: four max-cut local searches from an all-zero start, which the rule counts as construction because that start is degenerate; three live phases missed (a knapsack add-and-swap search, two p-median refinements); three inert phases read as none (Steiner leaf pruning decided by equality tests, which are no ordering decision, and a dead `linprog` call); two sides without a phase by the notes and two live ones measured inert, all but one through surgery (the exception, a knapsack MILP whose fallback ran on every instance, may be right).

**Census open-1** (stage run of 29 November, 2.5 minutes on 8 workers for 682 attempts and 192 reference runs). Shares of valid attempts with a phase, then of those, the effect; within-problem score is an attempt's score less the mean of the model's valid attempts at its problem (counts in brackets). Intervals and raw means are in `analysis/phases/report.txt`.

| Model | Family | Valid | With a phase | Working | Changed | Inert | Unknown | Within problem: construction only / inert / working |
|---|---|---|---|---|---|---|---|---|
| 4B | all | 393 | 19% (74) | 74% | 12% | 5% | 8% | −0.006 (319) / −0.014 (4) / +0.092 (55) |
| 4B | bin-packing | 46 | 0% | | | | | |
| 4B | blackbox | 54 | 69% (37) | 100% | 0% | 0% | 0% | −0.114 (17) / – / +0.053 (37) |
| 4B | knapsack | 59 | 0% | | | | | |
| 4B | makespan | 63 | 0% | | | | | |
| 4B | max-cut | 57 | 46% (26) | 42% | 35% | 4% | 19% | +0.021 (31) / +0.172 (1) / +0.200 (11) |
| 4B | p-median | 33 | 21% (7) | 100% | 0% | 0% | 0% | −0.035 (26) / – / +0.130 (7) |
| 4B | set-cover | 57 | 0% | | | | | |
| 4B | steiner-tree | 24 | 17% (4) | 0% | 0% | 75% | 25% | +0.011 (20) / −0.076 (3) / – |
| 27B | all | 289 | 53% (154) | 66% | 4% | 27% | 3% | −0.005 (135) / −0.001 (41) / +0.028 (102) |
| 27B | bin-packing | 56 | 23% (13) | 8% | 8% | 85% | 0% | −0.005 (43) / +0.016 (11) / +0.023 (1) |
| 27B | blackbox | 23 | 100% (23) | 78% | 0% | 22% | 0% | – / −0.136 (5) / +0.038 (18) |
| 27B | knapsack | 32 | 53% (17) | 53% | 0% | 41% | 6% | −0.007 (15) / +0.015 (7) / −0.015 (9) |
| 27B | makespan | 46 | 50% (23) | 30% | 13% | 52% | 4% | −0.014 (23) / +0.013 (12) / +0.081 (7) |
| 27B | max-cut | 35 | 89% (31) | 84% | 6% | 6% | 3% | +0.026 (4) / +0.007 (2) / +0.053 (26) |
| 27B | p-median | 33 | 88% (29) | 90% | 0% | 7% | 3% | −0.038 (4) / +0.094 (2) / +0.014 (26) |
| 27B | set-cover | 39 | 33% (13) | 85% | 0% | 8% | 8% | −0.012 (26) / −0.001 (1) / +0.029 (11) |
| 27B | steiner-tree | 25 | 20% (5) | 80% | 0% | 20% | 0% | +0.018 (20) / −0.006 (1) / −0.089 (4) |

Unknown among valid attempts: 1.5% (4B) and 1.7% (27B). The 4B rarely writes an improvement phase outside the black box and max-cut, and when it does the phase mostly works; its changed phases are max-cut flips with the gain's sign reversed, which drive the cut to the score's floor. The 27B writes one in half its attempts and a quarter of those are inert, most often after first fit decreasing, LPT and a greedy knapsack fill, as the readers saw. Within problem, attempts with a working phase score above construction-only ones (+0.09 and +0.03), while inert phases score like no phase at all. Working phases measured on every instance raise the score from 0.26 to 0.57 (4B, 55 attempts) and from 0.50 to 0.74 (27B, 95): they mostly start from weak constructions (a random cut, the centre of the box).

**Limitations.** What counts as a phase is decided by the code's shape, so a phase written without an ordering decision (Steiner leaf pruning by degree) or outside the entry function's top level, except through a call, is not seen, and such attempts count as construction only (three of 75 live sides in the reader sample). A search from a degenerate start is construction by definition. Where the first round of a restart loop, or a statement that builds the answer by calling an improving function, may itself contain improvement, only an improvement afterwards is conclusive and anything else is unknown. Surgery runs a modified program: it is sound only as far as the removed statements are separable, which the validity check on the construction alone tests but does not prove. A black-box search reads working as soon as the returned point beats the first evaluated one, which almost any search that evaluates more than one point achieves.

## Method comparison of members

The open-task counterpart of the method comparison on single-answer problems (`evotaste/method_eval.py`), for the evaluation after a run: do members solve the open tasks by another method than the base model or than each other, and does a lineage have a method of its own? It reads complete open-task evaluations (`python -m evotaste.evaluate run runs/<run> --suite open-tasks --adapters ... --samples 8 --tag T`, records under `runs/<run>/eval/open-tasks/<tag>/`, each with the program as run and the harness's assessment) and generates nothing. The config (`configs/open-method-eval/pilot-h.yaml`) names the tags, the labels read from each, the base model and every member's lineage and step.

Pairs are of valid attempts at one problem: a member against the base model (up to 40 problems per member), two attempts of one member (16), two lineages at the same step (24 problems for each of 10 seeded pairs of the 28 per step), and two attempts of the base model (64, the floor). Each unit's problems are spread over the two roles as evenly as availability allows and drawn seeded; the side shown first is a coin flip. With pilot H's two steps that is about 1,440 pairs. The judge is the census's (the plain 27B, its definitions and prompt, the constrained reply and one retry), and the judge stage writes the 120-pair reader sample when it completes. The phases stage reads every valid attempt with the phase instrument.

The report gives, per role and overall, with intervals from the problem bootstrap within families:
- the level (mean score, valid share, mean score of valid attempts, best of the samples), and member minus base, paired by problem;
- the shares judged different and variant-or-different for each kind and step, each against the floor on the problems both have;
- the improvement habit (share with a phase, share of phases that work, within-problem scores of construction-only, inert and working attempts), and member minus base;
- the lineage signature, for the mechanical features (has a phase, has a working phase, each kind) and the keyword groups of the judge's approach descriptions (as in the census report): the problems' share of the variance, the lineages' intraclass correlation on values centred by problem with its p against lineage labels shuffled within problems, and the rank correlation across lineages of the training profile with the selection profile (exact permutation p, eight points);
- the share of attempts importing a library outside the statement, per label and per step.

A dry run on fabricated evaluations (pilot H's committed probes standing in for samples: `results/open-tasks/_dev/open-method-eval/`, outside git) built 1,310 pairs, measured 1,944 valid attempts with the instrument in 3 minutes, built every judge prompt with the 27B's tokenizer (2,025 tokens on average, at most 4,230, 107 programs cut), wrote fabricated verdicts and the reader sample, and ran the report from disk in 8 s. Even there, with two probes per lineage, "has a phase" differs between lineages beyond the shuffled labels (intraclass correlation 0.05 to 0.06, p at most 0.003); the judge's features, fabricated, do not.

## Spec points settled here

- About a hundred problems: twelve families of eight settings would make 96, of which the census uses the open two thirds, 64 problems; the held-back families have no code yet (writing it would mean looking at them, and running it would break the rule).
- Ten CPU seconds per attempt: four instances of 2 s and one repeat, at most 10 s.
- "A fixed seed made available": the seed is an argument and seeds the global generators; reproducibility is checked by the repeat run, and the clock is blocked so that no program can stop by time.
- The modal attempt for the best-against-modal pair is the medoid under the construct distance, chosen before any verdict.
- The trivial band holds by construction (the trivial program is the anchor); the reported checks are the other three programs and the order.

## Known limitations

- The clock is blocked only on its direct routes. Still open: `datetime`'s present time (a C type that cannot be patched), timers inside libraries (`timeit`, HiGHS's `time_limit`), waits with a timeout in another thread (`threading.Timer`), and code the program compiles under a file name of its own. The statement's first clause, "Your code cannot read the clock", is therefore not strictly true; its second, about the `time` module, is. Rewording it would change every problem built afterwards and so the problems code, which the `open-1` entry of `census.EARLIER` would then no longer describe; the census's and pilot H's statements stay as they were built. A program whose answer then depends on load is caught by the repeat run only when its two runs differ: an anytime search stopped by a CPU-time signal (before the guard) scored about 0.93 or 0 at random in the audit. None of the 2,048 programs of the census and of pilot H's first steps used any of these routes.
- A program can read the harness's memory or the black-box function's hidden parameters by introspection (`f.__closure__`, `gc`): returning the shift scores 1 with no evaluation. Through the same cell it can reset the call counter and evaluate past its budget (0.745 with five times the budget, against 0.716 within it, for the (1+1)-ES on `ellipsoid-d5-b2000`). In-process hiding is not achievable; the black box is a selection family, so this never enters a training reward. None of this is ordinary heuristic code; record inspection should watch for it.
- The import limit is a guard inside the program's own interpreter: it stops every ordinary import, but a program that takes the wrappers out of `sys.meta_path`, executes a library's files itself or starts another interpreter is not stopped. None of this is ordinary code.
- CPU time itself grows by up to half under heavy load, so a program within about a third of the limit may be late on a loaded machine and not on an idle one.
- On five families R is a heuristic: a candidate better than the strong program's longer run scores 1, so the top of the scale cannot tell such candidates apart.
- Scores of a setting vary with its instances: the mean of four instances moves by 0.01 to 0.07 for the standard program, so a setting can fall out of a band by its draw (see the self-test's history).
- The construct profile is coarse and lexical, as in the method census, and the modal attempt is only as good as it.
- The determinism check is one repeat of the first instance, so a program whose answers differ only sometimes is caught only sometimes (a 4B census attempt at max-cut: in 4 of 6 scorings); its reward is then its score or 0 at random, lower on average than a reproducible program's.
