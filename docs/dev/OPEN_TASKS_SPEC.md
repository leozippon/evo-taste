# Build spec: open-task census

Ground rules of `docs/dev/ROUND2_SPEC.md` and `docs/dev/SCALE_SPEC.md` apply (secrets, blind line, shared machine and GPUs, kill by PID only, runtime output outside git).

## Why

The method census (`docs/logbook/PROJECT_LOG_2026-11-28.md` and `-29.md`) found that on problems with one correct answer a model solves a problem the same way every time, at 1.7B, 4B and 27B alike, and that a different method, where one can be induced, earns nothing: every correct method is paid the same. Taste in the project's sense needs tasks on which the method is a free choice with consequences. This work package builds a small set of such tasks and measures, without any training, whether a model's own attempts at them differ in method and in outcome. It is a feasibility check for a possible new environment, not the environment.

## What an open task is

A problem that asks for a program and has no single correct answer: any valid program earns something, better programs earn more. The program is run in the sandbox on hidden instances and scored by the quality of what it returns. Heuristic optimisation is the model case: packing, routing, scheduling, covering, cutting, caching, search under a budget.

Requirements for every task family:

- **Statement.** States the function to write (name, argument, return value), the objective in words, the validity conditions, the per-instance time limit, and that the score is the average quality over hidden instances of the stated kind and size. It names no method and gives no hint of one.
- **Instances.** A seeded generator with parameters (size, distribution, constraints). Different parameter settings make different problems of the family; instances shown in the statement as examples are never among the hidden ones.
- **Scorer.** Checks validity strictly (an invalid or late answer scores 0 for that instance, a crash scores 0) and maps quality to [0, 1], monotone in quality, with room above a naive valid solution and below the best known: a trivial valid answer should land around 0.2 to 0.4, a good standard heuristic around 0.6 to 0.8, and a strong one above 0.9. Normalise per instance against a cheap baseline and a bound or strong reference computed by the family's own code, so that scores are comparable across instances.
- **Determinism and cost.** Scoring an attempt costs at most about 10 CPU-seconds in total (a few instances, a time limit of 1 to 2 seconds each); candidate programs run with a fixed seed made available to them, so that a randomised heuristic is reproducible. Scores must not depend on machine load: use CPU-time limits as the code verifier does, and fail loudly on a verdict that could not be decided.
- **Self-test.** Each family ships three reference programs (trivial valid, standard heuristic, strong) and one invalid one; a test asserts their scores fall in the intended bands and in the intended order on every parameter setting used.

About twelve families, each with about eight parameter settings, for about a hundred problems. Choose families that differ in structure and for which several well-known strategies exist (constructive greedy rules, local search, dynamic programming on a relaxation, randomised restarts, annealing, exact search on small cases): for example bin packing, Euclidean travelling salesman, makespan scheduling on identical machines, capacitated routing, set cover, maximum cut, graph colouring, multi-dimensional knapsack, cache eviction on a trace, shortest common superstring, black-box minimisation under an evaluation budget, rectangle packing. Split the families now, by a seeded draw recorded in a committed file, into open families and held-back families (about a third held back); this census uses open families only, and nothing may be run on held-back families.

## Census

Subjects: Qwen3-4B-Instruct-2507 and Qwen3.8-27B in 8-bit form, through the model profiles (`configs/models.yaml`); the 1.7B only if it produces valid programs often enough to be worth measuring (check on a handful of problems first). Thinking disabled, sampling as in training, 4,096 tokens, 8 attempts per problem. Reuse the existing prompt building, answer extraction for code, sandbox pool and chunked resumable records wherever they fit; the new code is the families, the scorer plumbing and the analysis.

For the judge, reuse the method judge (`evotaste/method.py`) with a definition of method for this domain: the algorithmic strategy that produces the returned solution (which construction rule, which kind of improvement or search, exact or heuristic, randomised or not), not parameter values, code organisation or naming. Pairs: up to two disjoint pairs of valid attempts per problem and model, and a swapped-repeat subset. Write a reader sample with key and instructions as the method census does.

## What to report

Per model, per family and overall, with intervals from a bootstrap over problems:

1. Validity: share of attempts that run and return valid answers; share cut off; answer length.
2. Level and spread: mean score; the within-problem standard deviation of the score across a model's attempts; best of 8 against the mean of 8; the share of problems on which the best attempt beats the median attempt by more than 0.1.
3. Method variation: share of pairs of valid attempts judged different, and variant or different; the mechanical construct distance for the same pairs.
4. Whether method matters: the absolute score gap of pairs judged different against pairs judged same; the share of problems on which the best-scoring attempt uses a different method from the most common one (by the judge on the pair best against a modal attempt).
5. Across models: on the same problem, how often the 4B and the 27B use different methods, and which scores higher.
6. A plain-language list, per family, of the strategies seen (from the judge's approach descriptions), with counts.

## Acceptance

All self-tests pass; a smoke run on two families when a card is assigned; then the full census on the cards assigned. Notes and commands in `docs/dev/OPEN_TASKS_NOTES.md`.

## WP-O2: open tasks in the engine, and pilot H

Design: `docs/design/open-tasks.md`. Makes the engine train, probe and evaluate on open tasks, and prepares the first pilot on the 4B. Existing runs and task kinds must be unaffected; the verifiers' rules version does not change (open tasks are scored by their own harness, whose version is recorded separately in every run that uses it).

### Task kind

A new task kind whose item is a problem of an open family: the statement as the census builds it, the hidden instances, and a graded reward, the mean instance score in [0, 1] (0 for no program, a cut-off answer, a crash, a late or invalid answer, or a program whose repeated run differs). Compliance means "a program was extracted"; the answer-format wrappers of Round 2 do not apply. The length rule applies unchanged. Scoring goes through the open-task harness and its sandbox pool, sized so that a step's rollouts are scored in about a minute without exceeding eight sandbox processes per worker; a verdict that cannot be decided fails the step loudly, as for code items.

### Families and their roles

By a seeded draw recorded in a committed file, the eight open families are split into five training families and three selection families. The four held-back families remain refused by every entry point. Roles are checked where items are drawn: the training stream draws from training families only, probes and evaluations from training and selection families, nothing from held-back ones.

### Training stream

Problems are generated, not drawn from a fixed pool: at each step a seeded draw picks family and parameter setting from each family's parameter ranges (wider than the census's eight settings, and never equal to a setting used for probes and evaluation), then fresh hidden instances. Families in equal shares. All members of a run see the same problems at a step, as now. There are no difficulty strata for this kind; if a family's settings need filtering to stay in the scoring bands, do it in the family, by its own self-test.

### Probes and evaluation

The census's 64 problems (eight settings of each open family, with their fixed hidden instances) are the probe and evaluation set: 40 of training families (settings never trained on) and 24 of selection families. Probes use one sample per problem; `evaluate run` takes a sample count. Reports give the mean score, the share of valid programs, and both by family role.

### Reading method mechanically

For every scored program record: whether it has an improvement phase after its construction (a loop that proposes changes to a complete answer and keeps better ones), of which kind as far as it can be told from the code (exchange or move local search, restarts, annealing, a solver call, sampling), and whether that phase changed the answer on the hidden instances — measured, not guessed, by running the program with and without its improvement phase where that can be done safely, or else by comparing its answer with the answer its construction alone gives; if neither is feasible for a program, record that it is unknown. This is the instrument for "did the lineage acquire a working habit of improvement", so its correctness matters more than its coverage: report the share of programs it cannot classify, and validate it against the reader notes in `results/open-tasks/open-1/reader-labels/` (the readers flagged inert improvement loops by hand).

### Pilot H

`configs/run/pilot-h.yaml`, model Qwen3-4B-Instruct-2507 (one card per worker):

- Six unseeded lineages `h1`–`h6`, centred rule, 32 problems × 4 attempts, 4,096 tokens, 40 steps, learning rate 2e-4 unless the first steps' deviation says otherwise (report deviation per update for the first five steps before letting the run continue; the 4B at 1e-4 moved four times more slowly than the 1.7B).
- Step 20 is clonable. Clones are added after step 20 has been looked at, not now.
- Probes at steps 0, 10, 20, 30, 40.
- Four workers on GPUs 1, 2, 5, 7 when they are free of pilot G's evaluation; the run must not start before I say so.

### Acceptance

Unit tests for the role split and its refusals, the stream (determinism, no probe setting ever drawn, equal family shares), the reward mapping including every zero case, and the mechanical reading on the reference programs and on a handful of the census's programs with known reader notes. A smoke run of two members for three steps with a probe on one card when I assign it. Notes in `docs/dev/OPEN_TASKS_NOTES.md` and the schema in `docs/dev/ENGINE_NOTES.md`.
