# Open-task notes

Internal notes on the task environment as it now is: the families and their roles, the score, the harness that runs a program, the problems of a run, the self-test, and the instruments that read how a member works. The design is `docs/design/open-tasks.md`; the engine that trains on these tasks is in `docs/dev/ENGINE_NOTES.md`, the sandbox in `docs/dev/INFRA_NOTES.md`, and the audit of the scorers in `docs/dev/audits/OPEN_TASKS_AUDIT_2026-11-29.md`.

## Code and commands

| File | Role |
|---|---|
| `configs/open-tasks-split.yaml`, `open-tasks-roles.yaml`, `open-tasks-roles-2.yaml` | the committed draws that give every family its role; never edited |
| `evotaste/open_tasks/__init__.py` | roles, the registry of families, the blind refusal and its one exception |
| `evotaste/open_tasks/core.py` | the family interface, strict validity helpers, the score map, the reference programs, the statement |
| `evotaste/open_tasks/<family>.py` | one module per family: `FAMILY` (generator, fixed settings, validity check and objective, reference value, statement parts) and, for a training family, `draw` |
| `evotaste/open_tasks/programs/<family>/` | each family's reference programs: `trivial.py`, `standard.py`, `strong.py`, `invalid.py` |
| `evotaste/open_tasks/harness.py` | running a program on hidden instances in the sandbox and scoring what it returns; the scoring version |
| `evotaste/open_tasks/problems.py` | building problems: a run's fixed set and its training stream |
| `evotaste/open_tasks/selftest.py` | the reference programs on a run's problems, or on development problems |
| `evotaste/method/phases.py` | the mechanical reading of improvement phases |
| `evotaste/method/comparison.py`, `judge.py`, `configs/judge.yaml`, `configs/comparison/` | the method comparison of members: pairs, phase readings, the judge, the reader sample |
| `evotaste/method/report.py`, `stats.py` | its report |
| `evotaste/method/run_report.py` | a run at a glance over its probe steps |

All commands run from the repository root after `source scripts/env.sh`.

| Step | Command |
|---|---|
| Self-test of a prepared run's problems (no GPU) | `python -m evotaste.open_tasks.selftest --run runs/<name> [--steps K]` |
| Self-test on development problems (no GPU) | `python -m evotaste.open_tasks.selftest [--families F,G] [--draws N]` |
| A run at a glance (no GPU) | `python -m evotaste.method.run_report runs/<name> [--out DIR]` |
| Method comparison: pairs, phase readings (no GPU) | `python -m evotaste.method.comparison pairs\|phases configs/comparison/<name>.yaml` |
| Method comparison: the judge (one card with 42 GB free) | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.method.comparison judge configs/comparison/<name>.yaml [--shard i/n]` |
| Its report (no GPU) | `python -m evotaste.method.report configs/comparison/<name>.yaml [--labels FILE ...] [--boot 1000]` |

## Families and roles

Every family's role comes from three committed files, each recording a seeded draw made before the code of its families existed. `open_tasks.roles()` composes them and refuses to answer unless each file records exactly its draw (`random.Random(stable_seed(key, seed)).sample(sorted(names), k)` under Python 3.12, as each file's header states; the headers name that function's place and a build specification as they were before the clean-up, and the function is now `evotaste.seeds.stable_seed`).

| File | Draw | Result |
|---|---|---|
| `open-tasks-split.yaml` (29 November) | 4 of 12 families held back | blind: colouring, cvrp, strip-packing, tsp |
| `open-tasks-roles.yaml` (29 November) | 3 of the 8 others for selection | selection: blackbox, knapsack, max-cut; training: bin-packing, makespan, p-median, set-cover, steiner-tree |
| `open-tasks-roles-2.yaml` (5 December) | 12 further families in a drawn order: the first 2 blind, the next 3 selection, the rest training | blind: closest-string, weighted-tardiness; selection: facility-location, job-shop, linear-ordering; training: bandwidth, flow-shop, generalised-assignment, graph-partition, independent-set, max-sat, quadratic-assignment |

That makes 24 families: 12 training, 6 selection, 6 blind. Training families feed the training stream and the fixed problems; selection families the fixed problems only.

**The blind line.** Nothing is generated, built, loaded, scored or self-tested for a blind family. Every entry point reaches a family through `open_tasks.family(name)`, `open_tasks.module(name)` or `open_tasks.families(role)`, which raise `Blind` for one, whether or not its code is registered; the builder, the stream's draw, the scorer and the self-test all go through them, and a test tries each with every blind family.

The protocol's one exception is the blind evaluation of a harvest (`python -m evotaste.harvest blind`; `docs/dev/ENGINE_NOTES.md`, "Harvest"). Its guard refuses unless the run's harvest manifest is committed and unmodified and names the very adapters on disk, and writes the opening to `docs/blind-ledger.md`; what it returns is a receipt (`open_tasks.Receipt`, the ledger line), and `open_tasks.unseal(receipt)` is the only thing that lets a process reach the registered blind families. The seal is a flag of the process: the blind evaluation unseals itself and hands the receipt to the processes that build its problems (`problems.build(jobs, receipt)`), and every other process, the ones `worker prepare` builds with included, stays sealed. The blind problems are built at that moment into the blind evaluation's own directory and are never part of a run's fixed set; `evaluate run` refuses the tag `blind`, the method comparison refuses to read it, and `families()` without a role never lists a blind family, so nothing that trains, probes or evaluates on the fixed set can meet one. The refusals are tested one by one: no receipt, a forged one, a missing, uncommitted, staged-only or modified manifest, a manifest of another run or scoring version, an adapter that is missing or differs.

**The registry.** `open_tasks.MODULES` maps a family's name to its module. Eight families are registered: the five training and three selection families of the first two draws. The sixteen further modules being written are registered when they are integrated; until then `family` refuses their names as unknown.

**The family interface** (`core.Family`) is one module per family exposing `FAMILY`: the function a program must define and its arguments, the statement's parts (task, answer, validity conditions, an example), the objective's sense, whether the gap to the reference is relative, the score's resolution `epsilon`, the fixed `settings`, and the functions `describe`, `generate`, `value` (the objective of a valid answer, or `Invalid` with the first condition it breaks) and `reference`. A training family's module also defines `draw(rng)`, which draws a setting for the training stream from the family's ranges; a family's settings, ranges and scorer are thus in one place. Validity is checked on plain JSON values, strictly: an int is never a bool or a float, indices are distinct and in range, capacities and coverage are checked exactly in integers, the black box's bounds exactly on finite floats.

The eight registered families:

| Family | Function | Instances | Reference value R | Trivial / standard / strong program |
|---|---|---|---|---|
| bin-packing | `pack(sizes, capacity, seed)`: bin per item | planted: bins filled to capacity less up to 1%, cut into 2 to 6 pieces | the planted optimum | next fit / first fit decreasing / minimum bin slack, then an ejection search |
| blackbox | `minimize(f, dimension, lower, upper, budget, seed)`: a point | rotated, shifted ellipsoid, discus and Rosenbrock in 5 to 15 dimensions, budgets of 2,000 to 20,000 calls | the minimum 0 | the centre of the box / (1+1)-ES with the one-fifth rule / CMA-ES, then Nelder-Mead |
| knapsack | `choose(values, weights, capacities, seed)`: indices | multi-dimensional, as Chu and Beasley's set: 250 to 500 items, 5 to 30 dimensions | the strong program at 8x | items in order while they fit / greedy by value over capacity-weighted weights / greedy by LP-dual pseudo-utility, then drop-and-refill |
| makespan | `schedule(durations, machines, seed)`: machine per job | planted: each machine's time cut into 2 to 6 jobs | the planted optimum | round robin / LPT / LPT, then moves and swaps from the busiest machine with kicks |
| max-cut | `cut(n, edges, seed)`: side per vertex | Erdos-Renyi and geometric graphs, 100 to 800 vertices, unit or random weights | the strong program at 8x | alternate sides / greedy placement / tabu search over flips |
| p-median | `centres(points, p, seed)`: indices | 100 to 400 points, uniform, clustered or mixed, p from 5 to 50 | the strong program at 8x | the first p points / greedy addition / greedy addition, then Teitz-Bart interchange with kicks |
| set-cover | `cover(n, sets, costs, seed)`: indices | as Beasley's sets: 100 to 500 elements, 500 to 2,000 sets, densities 2 to 5%, costs 1..20 to 1..1000 | the strong program at 8x | the first set of each uncovered element / Chvatal's greedy / greedy, then destroy and repair |
| steiner-tree | `connect(n, edges, terminals, seed)`: edge indices | random sparse graphs, grids and geometric graphs, 150 to 500 vertices, 20 to 125 terminals | the strong program at 8x | every edge / Kou-Markowsky-Berman / shortest-path heuristic from 32 roots with MST and pruning |

Each has eight fixed settings (`SETTINGS` in its module, with the reasons for what was left out). They were chosen on development seeds so that the standard program lands in its band: the common shapes on which it is optimal or hopeless were left out.

## Score

On an instance with trivial value t (the trivial program's answer, computed on the host) and reference value r, a valid answer of value v scores

    1 - 0.7 * log(1 + g / eps) / log(1 + g_t / eps), at least 0.01, and 1 when g <= 0,

where g and g_t are the gaps of v and of t to r, relative to r (black box: absolute). It is 0.3 at the trivial answer and 1 at the reference, monotone, linear in the gap below eps and logarithmic above, so eps sets where the scale is steep; a family's eps was chosen on development seeds so that its standard program lands near the middle of its band (0.6 to 0.8) and its strong program above 0.9. An invalid, late or crashed answer scores 0, and an attempt's reward is the mean over its four instances. Planted optima and the black box's minimum are exact; elsewhere R is the strong program run on the host with eight times its search, so R is never worse than the strong program and a better candidate saturates at 1. Host-side references run with BLAS on one thread and the hash seed fixed at 0, as programs do in the sandbox, so R does not depend on the machine or the process.

## Statements

`core.statement` renders one template for every family: the signature, what the function computes and that smaller or larger is better, the arguments, what to return, the validity conditions, the hidden instances of the setting in words (kind and size, never a planted structure), how an instance is scored, the rules (CPU time, no clock, determinism and the seeded global generators, the libraries), and a small hand-written example whose answer is valid and follows no rule in particular. `problems.question` appends the answer instruction: one fenced Python block that defines the function. Statements name no method: a test checks every statement of every fixed setting, and of twenty drawn settings of each training family, against a list of method words. Prompts are 620 to 770 tokens.

## Running a program

Each hidden instance is one sandbox run (`evotaste.sandbox.run_python`): `harness.HARNESS` is the main program and the candidate's code is `solution.py`. The harness

- reads the instance file and deletes it, so the program receives its arguments and nothing else;
- blocks the clocks for the program's own code: when called from `solution.py` or from code the program compiled from a string, the `time` module's clocks, its calendar functions when they read the present time, `os.times`, `resource.getrusage` and the timer signals raise; libraries keep theirs;
- lets nothing but the statement's libraries be imported: every import finder is wrapped so that it finds nothing outside the standard library, NumPy and SciPy, whoever asks, so a program sees any other package as missing;
- makes SciPy's HiGHS single-threaded when SciPy loads it (it sizes its thread pool by the host's CPUs, more threads than a job may start);
- seeds `random` and `numpy.random` with the instance's seed, calls the function, and writes the return value as JSON to the real standard output (NumPy arrays and scalars as lists and numbers; anything else is a crash).

The host parses that value and checks it against its own copy of the instance, so a program that alters its arguments changes nothing the scorer reads; output written in the harness's place is read as untrusted, and anything that is not a well-formed result is a crash.

Time is CPU time: each run has the problem's limit (2 s, Python's start and the harness included, about 0.1 s) as its CPU limit, and a run whose processes together used more is late too; the wall clock only stops a program that sleeps or blocks. A run starved of CPU is retried, and one that stays undecided raises `Undecided`: it is never scored, the step or chunk fails and is made again. The first instance is run twice in fresh processes, and a program whose two runs disagree scores 0 on every instance (one run late makes that instance late instead).

`harness.score_attempts` gives an attempt its outcome: `ok`, `cut off` (the answer reached the token limit; its program is not run), `no program` (no closed fenced Python block), `crash`, `late`, `invalid`, `nondeterministic`. Every outcome but `ok` has reward 0 on the instances it concerns, and a test produces each of them in the real sandbox.

**Signs of introspection.** A program can read what it is not given (the black box's hidden parameters, the harness's memory) by introspection, and nothing inside its own interpreter can prevent that. It is recorded instead: every attempt's record has `introspection`, the signs found in the program's text by a static reading (`harness.introspection`), which changes neither the run nor the score. The signs are attribute names, in code or as strings (the full lists are `harness.INTROSPECTION`), of four kinds: `closure` (such as `__closure__`, `cell_contents`, `__defaults__`), `code object` (`__code__` and the `co_` names), `globals` (`__globals__`, `__builtins__`, `__dict__`; also `globals()`, `locals()` or `vars()` called without an argument) and `frame` (such as `_getframe`, `f_back`, `f_locals`, `f_globals`); the modules `gc` and `inspect` when imported or used; and `function attribute` (an attribute of an argument that is a function, as the black box's `f` is, read or set directly or through `getattr`, `setattr`, `hasattr`, `delattr`, `dir` or `vars`). A program that does not parse has none. The flag is a net with wide meshes on purpose: a sign is not proof of cheating (reading `__dict__` of one's own object is flagged), and a program that hides the names in strings passes. The run report counts flagged probe attempts, and the comparison report and the harvest report count them per adapter and give its scores with and without them. None of the reference programs is flagged.

All of a process's sandbox runs, the scorer's and the phase instrument's alike, go through one pool of 8 sandbox threads (`evotaste.sandbox.pool`).

**The scoring version** is `harness.SCORING`, now 4: the first version, then the three fixes of the audit (imports limited to the statement's libraries and malformed output scored as a crash; the sandbox refusing the kernel's key-store calls; the wider clock guard). What it is for is in `docs/dev/ENGINE_NOTES.md`.

## The problems of a run

A problem is a record: `id`, `family`, `setting` (a fixed setting's name, or null for a drawn one), `params`, `question`, `instances` (each with the `seed` its program is called with), `anchors` (t and r per instance), `time_limit_s` and `memory_mb`. The limits are constants of the environment (`problems.INSTANCES` 4, `TIME_LIMIT_S` 2, `MEMORY_MB` 1024): the settings, resolutions and reference programs were chosen for them. `worker prepare` builds a run's problems once into `runs/<name>/problems/`, 8 processes at a time, and nothing else ever builds or changes them.

**The fixed set** is every fixed setting of every registered training and selection family, with instances from the run's `fixed_seed`: 64 problems for the eight registered families, 40 of training families and 24 of selection families. It is the probe set and the evaluation set. With `fixed_seed: 20261129` it is, record for record, the problem set of the first census and of pilot H (checked against their files when the builder was rewritten).

**The training stream.** Problem j of step t is of training family F[(t · P + j) mod |F|], with F the sorted training families and P the run's `training.problems`, so families take equal shares. Its setting is drawn from the family's ranges (`draw`) and redrawn while it equals a fixed setting; the setting, the instances and the seeds programs are called with come from (the run's `seed`, t, j) alone, so every member sees the same problems at a step. The ranges are shapes around the fixed settings, wider in size and in their continuous parameters, off the shapes on which the standard program leaves its band:

| Family | Shapes |
|---|---|
| bin-packing | capacity 1000: 30–60 bins cut in 2–4 pieces of 100–150 to 650–700, slack 10–20; 40–80 bins in 3–5 pieces of 100–500, slack 10–15; 40–60 bins in 3–4 pieces of 150–450, slack 8–12. Capacity 10,000: 30–50 bins in 4–6 pieces of 800–3,500, slack 80–120 |
| makespan | length 1000: 5–50 machines in 2–4 jobs of 100 to 600–800; 5–40 in 3–5 jobs of 100–500; 10–30 in 3–6 jobs of 50–500. Length 10,000: 15–40 machines in 2–4 jobs of 1,000–7,000 |
| p-median | uniform, 100–400 points, p from 5 to min(50, n/6); clustered, 200–400 points, p 5–40, 8–20 clusters of spread 400–800; half uniform, 300–400 points, p 10–25, 8–12 clusters of spread 400–600 |
| set-cover | 100–150 elements in 500–750 sets of density 5%, costs to 100; 200–500 elements in 1,000–2,000 sets of density 2%, costs to 20, 100 or 1,000; 250–350 elements in 1,250–1,750 sets of density 3 or 4%, costs to 100 |
| steiner-tree | random graphs of 150–500 vertices with 2 to 2.5 edges per vertex, 20 to min(125, n/4) terminals, weights to 10 or 100; grids of side 12–20 with 15–40 terminals; geometric graphs of 200–400 points joined to 4–6 neighbours, 20–40 terminals |

A step's file is written when all its problems are built, so an interrupted prepare keeps its finished steps and continues. Anchors cost CPU: about 35 s per step of 32 problems of these five families on 8 processes.

## Self-test

`python -m evotaste.open_tasks.selftest --run runs/<name>` runs the four reference programs of every family on every hidden instance of the run's fixed problems (and, with `--steps K`, of its first K stream steps), as attempts are scored, and checks on each problem that the trivial, standard and strong programs are valid and reproducible and score within their bands (about 0.3, 0.6 to 0.8, at least 0.9), in that order, and that the invalid program is invalid on every instance. It exits with status 1 when a check fails. This is the check to run on a prepared run before it trains. On the smoke run's problems (5 December; fixed seed 20261129, the stream of seed 2027): all 64 fixed problems pass, as they did on 29 November, and 45 of its 48 stream problems; the three failures are drawn settings on which the standard program scores just above its band's limit of 0.8 (first fit decreasing at 0.804 and 0.814, LPT at 0.808), within what a setting's instances move its score. The first such run also showed that the set-cover family's invalid program was not always invalid: it stopped once 99% of the elements were covered, which on small instances can be all of them (one instance of one stream problem). It now never takes a set that would cover the last uncovered elements. The program anchors no score, so the scoring version did not change.

Without `--run` it builds problems from development seeds: every fixed setting and four drawn settings of each training family. On 5 December, with the eight registered families, 81 of 84 such problems passed: all 20 drawn ones, and all fixed ones but three whose four fresh instances put a program just outside its band (first fit decreasing at 0.800 and LPT at 0.815 against a limit of 0.8, the set-cover strong program at 0.874 against 0.9). Per family, the standard program ranged over 0.62 to 0.82 and the strong one over 0.87 to 1.00. A setting's score moves by 0.01 to 0.07 with its instances, so this mode shows how much room a setting has; it is not a gate. On the fixed problems of seed 20261129 all 64 pass (29 November; the problems are unchanged since).

## Reading method mechanically

For a scored program the instrument (`method/phases.py`, `measure`) says whether it has an improvement phase after its construction, of which kinds as far as the code tells (local search, restarts, annealing, solver; for the black box sampling and direct search), and what that phase did on the hidden instances, measured on the program as it runs. The rules are in the module's docstring; in outline:

- The static reading marks the entry function's top-level statements that are improvement-shaped: a loop that, under an ordering decision, changes something the returned answer is assembled from and that existed before it (or removes from it, or adds to what an earlier loop filled); a loop keeping the better of fresh answers; an exponential acceptance; a solver call or a block that tries a solver with code after it; a call of the program's own function that does one of these.
- Observation runs the program unchanged in the sandbox with the entry function watched through `sys.monitoring`: at the first line of each top-level statement the return expressions are evaluated (random generators saved and restored around), which gives the answer the program would have returned there. The construction ends at the last statement that changes that answer while not improvement-shaped, or while the answer is not yet valid with a score of at least 0.15. The phase's effect is the final answer against the answer at that point.
- Surgery is the fallback when observation cannot separate the phase: the statements that caused it and the phase after the construction become `pass`, loops keeping the best of fresh answers stop after their first round, and the rest runs as the construction alone. If that construction is not valid and non-degenerate, those statements were construction and the observation is read again with them counted as such.
- For the black box the calls of f are recorded: the search worked when the point returned is strictly better than the first point evaluated.

A reading's effect is working (improved the answer on some instance), changed (changed it, never for the better), inert (changed nothing where the construction was below the reference), nothing to gain (the construction already reached the reference everywhere), or unknown. A program must reproduce the value it was scored with on every instance; otherwise, or when an instance cannot be measured and none shows an improvement, it is unknown. Runs get twice the problem's CPU limit for the watch, which is harmless since programs cannot read the clock. `phases.READING` is the instrument's version: kept readings of another version are made again (the run report) or refused (the comparison's stage).

**Validation** (29 November). The reference programs: the trivial and standard programs have no phase (the black box's standard program, a (1+1)-ES, is a search by design and reads working), and the strong programs read working, nothing to gain or, on 2 of 64 problems, unknown; a test checks this for every registered family. Against three readers' notes on 220 program sides of a 120-pair sample, the instrument agrees on 92% of the settled sides and reads no program the readers saw as inert or without a phase as working. About 1.6% of valid attempts come out unknown.

**Limitations.** What counts as a phase is decided by the code's shape, so a phase written without an ordering decision or outside the entry function's top level, except through a call, is not seen, and such attempts count as construction only (three of 75 live sides in the reader sample). A search from a degenerate start is construction by definition. An addition pass after a maximal greedy fill can read as a working phase although the two loops are one greedy pass (the audit's example; a limitation, not fixed). Where the first round of a restart loop, or a statement that builds the answer by calling an improving function, may itself contain improvement, only an improvement afterwards is conclusive. Surgery runs a modified program: it is sound only as far as the removed statements are separable. A black-box search reads working as soon as the returned point beats the first evaluated one. Two parts of the instrument know families by name: the forms under which two answers count as the same solution (`canonical`: bin and machine numbers, the two sides of a cut, the order of chosen indices) and the black box's call counter; a family without an entry there is compared by its raw answer, so a relabelled but identical answer reads as changed. The sixteen further families need their entries when they are integrated.

## A run at a glance

`python -m evotaste.method.run_report runs/<name>` prints, per member and committed probe step and for the base model's probe, the mean score, the mean score of valid programs and the share of valid programs by role, the answer length and the share cut off, the deviation of the probed adapter from the base model, and, from the instrument applied to the probe's valid programs, the share with an improvement phase and the share of those that work, by role; then the members that failed, with the step and the reason; the probe attempts of every member, step and role by outcome, with the number whose program shows a sign of introspection; and every member's deviation per update. The instrument's readings are kept per probe under `results/<name>/run-report/readings-<version>/`, so a later call measures only new probes.

Its last part is the trajectory of the protocol's first hypothesis: at every probe step, for each mechanical feature of method (has a phase, has a working phase, each kind of improvement) that varies there, how much of its variation lies between lineages. The figure is the intraclass correlation of the members on values centred by problem, with its p against member labels shuffled within problems (`stats.between_lineages`, the computation of the comparison report's lineage signature), by role, over the members of the population (baselines apart) and within each learning-rate stratum. A probe is one attempt per member and problem, so at one step the figure is coarse; its course over the probe steps is what the hypothesis is about. A feature that does not vary among the attempts read is left out, and one that varies only between problems has no variation left within them: its row shows `nan`.

## Method comparison of members

Do members solve the fixed problems by another method than the base model or than each other, and does a lineage have a method of its own? The comparison reads complete evaluations (`python -m evotaste.evaluate run ... --samples 8 --tag T`) and generates nothing but the judge's verdicts. The base model is the adapter-free member: its evaluation is read like any other, and a comparison whose only label is the base model's measures the base model's own variation of method.

The config (`configs/comparison/example.yaml`) names the run, the evaluation tags and the labels read from each (a label from one tag only), which label is the base model's (every other label is `<member>@<step>`), a seed, the caps, the number of pairs of members per step, the judge's file and the output directory.

**Pairs** are of valid attempts at one problem: a member against the base model, two attempts of one member, two members at the same step (a seeded subset of the pairs of members), and two attempts of the base model, which is the floor every other figure is set against. Each unit (a member, a pair of members, the base model) gets at most its cap of problems, spread over the two roles as evenly as availability allows and drawn seeded; the side shown first is a coin flip.

**The judge** (`configs/judge.yaml`, `method/judge.py`) is the plain 27B, never an adapter, decoding greedily under a JSON constraint: it names the approach of each program in at most 15 words, then gives the relation, `same`, `variant` or `different`. Its definition of method is the algorithmic strategy that produces the answer: the construction rule, the kind of improvement or search, exact or heuristic, randomised or not; not parameter values, tie-breaking, organisation, data structures or names. It sees the problem and the two programs as run, each cut to 1,500 tokens. A reply is parsed strictly; one that does not parse is asked for once more with twice the token budget. When the stage is complete it writes a sample of 120 pairs for independent readers, spread over kind, label, family and verdict, with the judge's own definitions as their instructions (`reader-sample.jsonl`, `reader-key.jsonl`, `reader-instructions.txt`). On the first census (29 November) three readers agreed with this judge on 76% of 120 pairs (kappa 0.64); they confirmed 33 of its 38 `different` verdicts and called different another 14 of the 45 pairs it called `variant`, mostly a construction alone against the same construction followed by a search.

**The phases stage** reads every valid attempt of every label with the instrument.

**Stages and what they refuse.** Pairs, each label's phase readings and the judge's verdicts are stages under the config's `out` (`evotaste/stages.py`). The pairs stage records its settings and the SHA-256 of each evaluation's summary; the phases stage the instrument's version and its evaluation; the judge stage the judge's whole file, its model's weights and server flags, and the SHA-256 of the pairs. A stage made from other evaluations, pairs or judge settings is neither continued nor read; the pairs are never redrawn; the judge stage is chunked, resumable and shardable.

**The report** gives, per role and overall, with intervals from a bootstrap over problems within families:

- the level (mean score, valid share, mean score of valid attempts, best of the samples), and member minus base, paired by problem;
- the shares judged different and variant-or-different for each kind and step, each against the floor on the problems both have, and with reader label files the readers' labels against the judge's;
- the improvement habit (share with a phase, share of phases that work, within-problem scores of construction-only, inert and working attempts), and member minus base;
- the lineage signature, for the mechanical features (has a phase, has a working phase, each kind) and the keyword groups of the judge's approach descriptions: the problems' share of the variance, the lineages' intraclass correlation on values centred by problem with its p against lineage labels shuffled within problems, and the rank correlation across lineages of the training profile with the selection profile (exact permutation p up to eight lineages);
- the share of attempts importing a library outside the statement, per label and per step, and per label the attempts whose program shows a sign of introspection, with its scores with and without them.

It writes `report.txt` and `figures.json` to `<out>/report/`.

## Known limitations

- The clock is blocked only on its direct routes. Still open: `datetime`'s present time (a C type that cannot be patched), timers inside libraries (`timeit`, HiGHS's `time_limit`), waits with a timeout in another thread, and code the program compiles under a file name of its own. The statement's "Your code cannot read the clock" is therefore not strictly true. A program whose answer then depends on load is caught by the repeat run only when its two runs differ. None of the 2,048 programs the audit read used any of these routes.
- A program can read the harness's memory or the black-box function's hidden parameters by introspection (`f.__closure__`, `gc`), and through the same cell reset the call counter. In-process hiding is not achievable and there is no defence; the black box is a selection family, so this never enters a training reward, but it does enter the harvest ranking. Attempts with a sign of it are flagged and the reports give scores with and without them (Signs of introspection); the ranking itself is on all attempts.
- The import limit is a guard inside the program's own interpreter: a program that takes the wrappers out of `sys.meta_path`, executes a library's files itself or starts another interpreter is not stopped.
- CPU time itself grows by up to half under heavy load, so a program within about a third of the limit may be late on a loaded machine and not on an idle one.
- Where R is a heuristic's value, a candidate better than the strong program's longer run scores 1, so the top of the scale cannot tell such candidates apart.
- Scores of a setting vary with its instances (Self-test).
- The determinism check is one repeat of the first instance, so a program whose answers differ only sometimes is caught only sometimes; its reward is then its score or 0 at random.
- The judge's `variant` hides part of what readers call a different method (above); its figures are to be read with the reader sample.
