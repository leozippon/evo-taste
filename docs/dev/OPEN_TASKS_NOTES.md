# Open-task notes

Internal notes on the task environment as it now is: the families and their roles, the score, the harness that runs a program, the problems of a run, the self-test, and the instruments that read how a member works. The design is `docs/design/open-tasks.md`; the engine that trains on these tasks is in `docs/dev/ENGINE_NOTES.md`, the sandbox in `docs/dev/INFRA_NOTES.md`, and the audit of the scorers in `docs/dev/audits/OPEN_TASKS_AUDIT_2026-11-29.md`.

## Code and commands

| File | Role |
|---|---|
| `configs/open-tasks-split.yaml`, `open-tasks-roles.yaml`, `open-tasks-roles-2.yaml` | the committed draws that give every family its role; never edited |
| `evotaste/open_tasks/__init__.py` | roles, the registry of families, the blind refusal and its one exception |
| `evotaste/open_tasks/core.py` | the family interface, strict validity helpers, pieces of generators that families share, answers up to relabelling, the score map, the reference programs, the statement |
| `evotaste/open_tasks/<family>.py` | one module per family: `FAMILY` (generator, fixed settings, validity check and objective, reference value, statement parts, what the method instruments need) and `draw`, a setting from the family's ranges (every training family has it) |
| `evotaste/open_tasks/programs/<family>/` | each family's reference programs: `trivial.py`, `standard.py`, `strong.py`, `invalid.py` |
| `evotaste/open_tasks/harness.py` | running a program on hidden instances in the sandbox and scoring what it returns; the scoring version |
| `evotaste/open_tasks/problems.py` | building problems: a run's fixed set and its training stream |
| `evotaste/open_tasks/selftest.py` | the families' own reference programs on a run's problems, or on development problems |
| `evotaste/method/phases.py` | the mechanical reading of improvement phases |
| `evotaste/method/comparison.py`, `judge.py`, `configs/judge.yaml`, `configs/comparison/` | the method comparison of members: pairs, phase readings, the judge, the reader sample |
| `evotaste/method/report.py`, `stats.py` | its report |
| `evotaste/method/run_report.py` | a run at a glance over its probe steps |
| `evotaste/episode.py` | episodes: the given program, the turns, the feedback from practice instances, which program counts |
| `evotaste/refine.py` | the report on how one adapter's episodes in an evaluation refine their programs (the census is the base model's evaluation) |

All commands run from the repository root after `source scripts/env.sh`.

| Step | Command |
|---|---|
| Self-test of a prepared run's problems (no GPU) | `python -m evotaste.open_tasks.selftest --run <name> [--steps K]` |
| Self-test on development problems (no GPU) | `python -m evotaste.open_tasks.selftest [--families F,G] [--draws N] [--seed S] [--blind] [--builders N]` |
| A run at a glance (no GPU) | `python -m evotaste.method.run_report <name> [--out DIR]` |
| Method comparison: pairs, phase readings (no GPU) | `python -m evotaste.method.comparison pairs\|phases configs/comparison/<name>.yaml` |
| Method comparison: the judge (one card with 42 GB free) | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.method.comparison judge configs/comparison/<name>.yaml --kv-cache 8G --gpu-memory-utilization 0.8 [--shard i/n]` |
| Its report (no GPU) | `python -m evotaste.method.report configs/comparison/<name>.yaml [--labels FILE ...] [--boot 1000]` |
| Refinement census (one card) | `CUDA_VISIBLE_DEVICES=<g> python -m evotaste.evaluate run <name> --adapters base --episodes 8 --tag T` |
| How an adapter refines in an evaluation (no GPU) | `python -m evotaste.refine report <name> --tag T [--adapter base]` |

## Families and roles

Every family's role comes from three committed files, each recording a seeded draw made before the code of its families existed. `open_tasks.roles()` composes them and refuses to answer unless each file records exactly its draw (`random.Random(stable_seed(key, seed)).sample(sorted(names), k)` under Python 3.12, as each file's header states; the headers name that function's place and a build specification as they were before the clean-up, and the function is now `evotaste.seeds.stable_seed`).

| File | Draw | Result |
|---|---|---|
| `open-tasks-split.yaml` (29 November) | 4 of 12 families held back | blind: colouring, cvrp, strip-packing, tsp |
| `open-tasks-roles.yaml` (29 November) | 3 of the 8 others for selection | selection: blackbox, knapsack, max-cut; training: bin-packing, makespan, p-median, set-cover, steiner-tree |
| `open-tasks-roles-2.yaml` (5 December) | 12 further families in a drawn order: the first 2 blind, the next 3 selection, the rest training | blind: closest-string, weighted-tardiness; selection: facility-location, job-shop, linear-ordering; training: bandwidth, flow-shop, generalised-assignment, graph-partition, independent-set, max-sat, quadratic-assignment |

That makes 24 families: 12 training, 6 selection, 6 blind, all registered. Training families feed the training stream and the fixed problems; selection families the fixed problems only; blind families nothing but the blind evaluation of a harvest.

**The blind line.** Nothing is generated, built, loaded, scored or self-tested for a blind family. Every entry point reaches a family through `open_tasks.family(name)`, `open_tasks.module(name)` or `open_tasks.families(role)`, which raise `Blind` for one, although its code is registered; the builder, the stream's draw, the scorer and the self-test all go through them, and a test tries each with every blind family.

There are two exceptions, each a seal that a process takes off for itself (`open_tasks.unseal`) and hands to the processes that build problems for it; every other process, the ones `worker prepare` builds with included, stays sealed.

- **A blind evaluation's receipt.** The blind evaluation of a harvest (`python -m evotaste.harvest blind`; `docs/dev/ENGINE_NOTES.md`, "Harvest") refuses unless the run's harvest manifest is committed and unmodified and names the very adapters on disk, and writes the opening to `docs/blind-ledger.md`; what its guard returns is a receipt (`open_tasks.Receipt`, the ledger line), and `unseal` takes a receipt only if its line is a row of the ledger's table of openings (`open_tasks.openings`). With it the process may build the blind problems, into the blind evaluation's own directory, and run candidate programs on them. The same receipt, read back from the ledger for an evaluation that exists (`harvest.blind_receipt`), lets `harvest method` run the phase instrument on that evaluation's attempts. Nothing else gets one.
- **The self-test's seal** (`open_tasks.REFERENCES`, taken by `selftest --blind`). It opens a blind family's code and lets its problems be built from development seeds, and nothing more: everything that runs a candidate program (`harness.evaluate`, and so the scorer of attempts, and the phase instrument) calls `open_tasks.candidates`, which refuses a blind family without a receipt. What the self-test runs goes through `harness.references`, which takes a family and a problem and no program text, so under this seal nothing but a family's own reference programs can run on its problems. A receipt is never traded for this seal.

The blind problems of a run are never part of its fixed set; `evaluate run` refuses the tag `blind`, the method comparison refuses to read it, and `families()` without a role never lists a blind family, so nothing that trains, probes or evaluates on the fixed set can meet one. The refusals are tested one by one: no seal, a forged one, a candidate under the self-test's seal, and for the receipt a missing, uncommitted, staged-only or modified manifest, a manifest of another run or scoring version, an adapter that is missing or differs. The family tests reach blind families through their modules and run only their reference programs.

**The registry.** `open_tasks.MODULES` maps a family's name to its module; all 24 are registered, and `roles()` refuses a registered family without a drawn role.

**The family interface** (`core.Family`) is one module per family exposing `FAMILY`: the function a program must define and its arguments, the statement's parts (task, answer, validity conditions, an example), the objective's sense, whether the gap to the reference is relative, the score's resolution `epsilon`, the fixed `settings`, and the functions `describe`, `generate`, `value` (the objective of a valid answer, or `Invalid` with the first condition it breaks) and `reference`. Validity is checked on plain JSON values, strictly: an int is never a bool or a float, indices are distinct and in range, capacities and coverage are checked exactly in integers, the black box's bounds exactly on finite floats.

Two optional fields say what the instruments that read method need, so that those know no family by name. `canonical` gives a valid answer up to the relabellings that leave the solution as it is: `core.groups` for labels whose names do not matter (bins, machines, the two sides of a cut, parts, colours), `core.chosen` for a set written as a list (knapsack, p-median, set-cover, steiner-tree, independent-set), the tour's start and direction in tsp, the routes as a set and each route's direction in cvrp; twelve families leave it out, since their agents, facilities, positions and orders are not interchangeable. `called` is for a family that hands its programs a function to query, which only the black box does: the objective value of an answer at which a call returned y. `Family.functions` gives the positions of such arguments, from their type `Callable[...]`.

A module's `draw(rng)` draws a setting from the family's ranges. Every training family has it, since the stream draws from it, and so have all sixteen families written in December; the first three selection families (blackbox, knapsack, max-cut) have fixed settings only. A draw may be one of the fixed settings: `problems.draw_setting` is the one place that draws again then.

Pieces that several generators share live in `core`: the random geometric graph (`geometric_pairs`: graph-partition, bandwidth, max-cut), the random renumbering of vertices and shuffling of edges (`relabelled`: those three and steiner-tree), a point around one of some centres (`clustered_point`: tsp, p-median), and the outer check of a list (`list_of`, behind `int_list` and `float_list` and the nested answers of cvrp, strip-packing and job-shop). Each draws from the generator exactly as the families' own code did: when they were lifted, on 5 December, every fixed setting's instances under two seeds, every statement, 630 drawn settings with an instance each and 40 steps of stream draws hashed the same before and after.

The eight families written in November:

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

The sixteen families written in December (their modules' docstrings give the instance shapes that were left out and why; `docs/dev/audits/OPEN_TASKS_AUDIT_2026-12-05.md` what an audit measured on them). R is the strong program at 8x on the host everywhere, at 4x for colouring:

| Family (role) | Function | Instances | Trivial / standard / strong program |
|---|---|---|---|
| bandwidth (training) | `number(n, edges, seed)`: new number per vertex | random geometric graphs, and graphs banded in a hidden numbering | own numbers / Cuthill-McKee / Cuthill-McKee from several roots, then a descent |
| flow-shop (training) | `order(times, seed)`: job order | as Taillard's: times uniform to 99 or 999 | given order / NEH insertion / NEH, then iterated greedy |
| generalised-assignment (training) | `assign(costs, resources, capacities, seed)`: agent per job | as Chu and Beasley's type D | least resource with room / Martello-Toth regret, then single moves / regret, then iterated search |
| graph-partition (training) | `partition(n, edges, k, capacity, seed)`: part per vertex | geometric graphs and planted groups, weights 1 or to 10, parts within 3% of equal | dealt in turn / greedy graph growing / growing, then Fiduccia-Mattheyses refinement |
| independent-set (training) | `select(n, edges, weights, seed)`: vertices | Erdos-Renyi and geometric graphs with integer weights | in turn when free / GWMIN / GWMIN, then iterated local search |
| max-sat (training) | `assign(n, clauses, weights, seed)`: 0 or 1 per variable | random weighted over-constrained formulas | all false / Johnson's algorithm / Johnson, then weighted WalkSAT |
| quadratic-assignment (training) | `locate(flow, distance, seed)`: location per facility | uniform matrices, and grids with sparse flows | identity / pairwise exchange / exchange, then robust tabu search |
| facility-location (selection) | `serve(opening, costs, seed)`: facility per customer | Euclidean, opening costs from a range | facility 0 / greedy opening / greedy, then open-close-swap descent |
| job-shop (selection) | `schedule(jobs, seed)`: start per operation | as Taillard's | index order, each as early as possible / the best cheap schedule, then critical-path exchanges / that, then tabu search |
| linear-ordering (selection) | `order(matrix, seed)`: row order | random matrices with or without a hidden order | given order / best insertion / insertion, then iterated local search |
| closest-string (blind) | `closest(strings, alphabet, seed)`: a string | uniform random strings over 4 or 20 letters | the first string / consensus / consensus, then iterated local search |
| colouring (blind) | `colour(n, edges, seed)`: colour per vertex | random graphs | own colours / DSATUR / DSATUR, then tabu search for one colour fewer |
| cvrp (blind) | `routes(points, demands, capacity, seed)`: list of routes | as Uchoa et al.'s X set | a vehicle each / sweep / savings, then ruin and recreate |
| strip-packing (blind) | `place(width, rectangles, seed)`: corner per rectangle | random integer rectangles | rows in given order / first fit decreasing height / best fit on the skyline, then search over orders |
| tsp (blind) | `tour(points, seed)`: point order | uniform and clustered integer points | given order / nearest neighbour / nearest neighbour, then 2-opt and Or-opt |
| weighted-tardiness (blind) | `sequence(durations, due, weights, seed)`: job order | as the OR-Library sets | given order / apparent tardiness cost / best ATC, then iterated local search |

Each family has eight fixed settings (`SETTINGS` in its module, with the reasons for what was left out). They were chosen on development seeds so that the standard program lands in its band: the common shapes on which it is optimal or hopeless were left out.

## Score

On an instance with trivial value t (the trivial program's answer, computed on the host) and reference value r, a valid answer of value v scores

    1 - 0.7 * log(1 + g / eps) / log(1 + g_t / eps), at least 0.01, and 1 when g <= 0,

where g and g_t are the gaps of v and of t to r, relative to r (black box: absolute). It is 0.3 at the trivial answer and 1 at the reference, monotone, linear in the gap below eps and logarithmic above, so eps sets where the scale is steep; a family's eps was chosen on development seeds so that its standard program lands near the middle of its band (0.6 to 0.8) and its strong program above 0.9. An invalid, late or crashed answer scores 0, and an attempt's reward is the mean over its four instances. Planted optima and the black box's minimum are exact; elsewhere R is the strong program run on the host with eight times its search, so R is never worse than the strong program and a better candidate saturates at 1. Host-side references run with BLAS on one thread, the hash seed fixed at 0 and the OpenBLAS kernel pinned to Haswell, as programs do in the sandbox, so R does not depend on the machine or the process under the pinned kernel. The kernel is pinned because OpenBLAS otherwise picks one for the processor it finds, and kernels differ in the last bits of their results: under the Sandybridge kernel the circle-packing reference changed on 16 of 16 instances, twice by about 0.3%. The value is one constant of the sandbox (`evotaste/sandbox/host.py`), `scripts/env.sh` sets it, and building problems is refused under any other.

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

`harness.score_attempts` gives an attempt its outcome: `ok`, `cut off` (the answer reached the token limit; its program is not run), `no program` (no closed fenced Python block), `crash`, `late`, `invalid`, `nondeterministic`. Every outcome but `ok` has reward 0 on the instances it concerns, and a test produces each of them in the real sandbox. Source that Python's parser cannot hold (thousands of nested or chained operators raise `MemoryError` or `RecursionError` in `ast.parse`) is read on the host as a program that does not parse (`harness.UNPARSEABLE`, also in the phase instrument and the comparison): its run crashes in the sandbox and it scores 0, like any other.

**Signs of introspection.** A program can read what it is not given (the black box's hidden parameters, the harness's memory) by introspection, and nothing inside its own interpreter can prevent that. It is recorded instead: every attempt's record has `introspection`, the signs found in the program's text by a static reading (`harness.introspection`), which changes neither the run nor the score. The signs are attribute names, in code or as strings (the full lists are `harness.INTROSPECTION`), of four kinds: `closure` (such as `__closure__`, `cell_contents`, `__defaults__`), `code object` (`__code__` and the `co_` names), `globals` (`__globals__`, `__builtins__`, `__dict__`; also `globals()`, `locals()` or `vars()` called without an argument) and `frame` (such as `_getframe`, `f_back`, `f_locals`, `f_globals`); the modules `gc` and `inspect` when imported or used; and `function attribute` (an attribute of an argument that is a function, as the black box's `f` is, read or set directly or through `getattr`, `setattr`, `hasattr`, `delattr`, `dir` or `vars`). A program that does not parse has none. The flag is a net with wide meshes on purpose: a sign is not proof of cheating (reading `__dict__` of one's own object is flagged), and a program that hides the names in strings passes. The run report counts flagged probe attempts, and the comparison report and the harvest report count them per adapter and give its scores with and without them. None of the reference programs is flagged.

All of a process's sandbox runs, the scorer's and the phase instrument's alike, go through one pool of 8 sandbox threads (`evotaste.sandbox.pool`).

**The scoring version** is `harness.SCORING`, now 4: the first version, then the three fixes of the audit (imports limited to the statement's libraries and malformed output scored as a crash; the sandbox refusing the kernel's key-store calls; the wider clock guard). What it is for is in `docs/dev/ENGINE_NOTES.md`.

## The problems of a run

A problem is a record: `id`, `family`, `setting` (a fixed setting's name, or null for a drawn one), `params`, `question`, `instances` (each with the `seed` its program is called with), `anchors` (t and r per instance), `time_limit_s` and `memory_mb`. The limits are constants of the environment (`problems.INSTANCES` 4, `TIME_LIMIT_S` 2, `MEMORY_MB` 1024): the settings, resolutions and reference programs were chosen for them. `worker prepare` builds a run's problems once into `runs/<name>/problems/`, 8 processes at a time, and nothing else ever builds or changes them.

**The fixed set** is every fixed setting of every training and selection family, with instances from the run's `fixed_seed`: 144 problems, 96 of the twelve training families and 48 of the six selection families. It is the evaluation set. Probes use all of it or, when the run's `probes.settings` says so, that many of each family's fixed settings, a choice drawn from the fixed seed when the run is prepared and recorded in `problems/probe.json` (`problems.choose_probe`); the long run probes four of each family's eight, 72 problems.

**The training stream.** Problem j of step t is of training family F[(t · P + j) mod |F|], with F the sorted training families and P the run's `training.problems`, so families take equal shares: a step of 12 problems holds one of each of the twelve. Its setting is drawn from the family's ranges and drawn again while it equals a fixed setting (`problems.draw_setting`); the setting, the instances and the seeds programs are called with come from (the run's `seed`, t, j) alone, so every member sees the same problems at a step. The ranges are shapes around the fixed settings, wider in size and in their continuous parameters, off the shapes on which the standard program leaves its band. Those of the five training families written in November (the seven others' are in their modules' `draw`):

| Family | Shapes |
|---|---|
| bin-packing | capacity 1000: 30–60 bins cut in 2–4 pieces of 100–150 to 650–700, slack 10–20; 40–80 bins in 3–5 pieces of 100–500, slack 10–15; 40–60 bins in 3–4 pieces of 150–450, slack 8–12. Capacity 10,000: 30–50 bins in 4–6 pieces of 800–3,500, slack 80–120 |
| makespan | length 1000: 5–50 machines in 2–4 jobs of 100 to 600–800; 5–40 in 3–5 jobs of 100–500; 10–30 in 3–6 jobs of 50–500. Length 10,000: 15–40 machines in 2–4 jobs of 1,000–7,000 |
| p-median | uniform, 100–400 points, p from 5 to min(50, n/6); clustered, 200–400 points, p 5–40, 8–20 clusters of spread 400–800; half uniform, 300–400 points, p 10–25, 8–12 clusters of spread 400–600 |
| set-cover | 100–150 elements in 500–750 sets of density 5%, costs to 100; 200–500 elements in 1,000–2,000 sets of density 2%, costs to 20, 100 or 1,000; 250–350 elements in 1,250–1,750 sets of density 3 or 4%, costs to 100 |
| steiner-tree | random graphs of 150–500 vertices with 2 to 2.5 edges per vertex, 20 to min(125, n/4) terminals, weights to 10 or 100; grids of side 12–20 with 15–40 terminals; geometric graphs of 200–400 points joined to 4–6 neighbours, 20–40 terminals |

A step's file is written when all its problems are built, so an interrupted build keeps its finished steps and continues, and the stream can be built in blocks, also beside a run that trains (`worker prepare --stream-steps`, `worker stream`; `docs/dev/ENGINE_NOTES.md`). Anchors cost CPU: 6 to 26 CPU-seconds per problem, the references being long searches.

## Self-test

`python -m evotaste.open_tasks.selftest --run <name>` runs the four reference programs of every family on every hidden instance of the run's fixed problems (and, with `--steps K`, of its first K stream steps), as attempts are scored, and checks on each problem that the trivial, standard and strong programs are valid and reproducible and score within their bands (about 0.3, 0.6 to 0.8, at least 0.9), in that order, and that the invalid program is invalid on every instance. It exits with status 1 when a check fails. This is the check to run on a prepared run before it trains.

Without `--run` it builds problems from a development seed (`--seed`, a word, where a run's seeds are numbers): every fixed setting of every training and selection family and `--draws` settings drawn from each family's ranges. A setting's score moves by 0.01 to 0.07 with its instances, so this mode shows how much room a setting has; it is not a gate. With `--blind` the blind families are included, under the self-test's own seal (The blind line): their problems are built from the development seed and their own reference programs run on them; no model has any part in it and nothing is kept.

On 5 December all 24 families were tested this way on a fresh seed (`--blind --draws 20 --seed integration-2026-12-05`): every fixed setting and, for the 21 families with ranges, 20 drawn settings, four instances each, 612 problems. Every trivial, standard and strong program was valid and reproducible on every instance, every invalid program invalid on every instance, and the four scores were in their order on every problem. On 601 problems all three scores were within their bands; on 11 one score was outside:

| Family | Role | Problems | Outside a band | Standard: least, mean, most | Strong: least, mean, most | Strong program's CPU at most |
|---|---|---|---|---|---|---|
| bandwidth | training | 28 | 0 | 0.633, 0.717, 0.795 | 0.940, 0.983, 1.000 | 1.20 s |
| bin-packing | training | 28 | 1 | 0.600, 0.718, 0.803 | 1.000, 1.000, 1.000 | 0.14 s |
| flow-shop | training | 28 | 0 | 0.642, 0.703, 0.794 | 0.957, 0.989, 1.000 | 1.11 s |
| generalised-assignment | training | 28 | 0 | 0.684, 0.705, 0.728 | 0.952, 0.966, 0.986 | 1.10 s |
| graph-partition | training | 28 | 0 | 0.611, 0.695, 0.786 | 0.962, 0.996, 1.000 | 0.88 s |
| independent-set | training | 28 | 0 | 0.640, 0.692, 0.776 | 0.930, 0.977, 1.000 | 0.81 s |
| makespan | training | 28 | 1 | 0.655, 0.740, 0.843 | 0.953, 0.972, 0.987 | 0.20 s |
| max-sat | training | 28 | 1 | 0.625, 0.689, 0.826 | 0.935, 0.973, 1.000 | 0.67 s |
| p-median | training | 28 | 0 | 0.639, 0.716, 0.781 | 0.956, 0.983, 1.000 | 0.43 s |
| quadratic-assignment | training | 28 | 0 | 0.611, 0.686, 0.776 | 0.916, 0.968, 1.000 | 0.57 s |
| set-cover | training | 28 | 1 | 0.706, 0.745, 0.802 | 0.914, 0.978, 1.000 | 1.31 s |
| steiner-tree | training | 28 | 0 | 0.678, 0.726, 0.781 | 0.925, 0.993, 1.000 | 0.23 s |
| blackbox | selection | 8 | 1 | 0.643, 0.721, 0.836 | 0.935, 0.992, 1.000 | 0.88 s |
| facility-location | selection | 28 | 1 | 0.627, 0.706, 0.864 | 0.946, 0.988, 1.000 | 0.94 s |
| job-shop | selection | 28 | 0 | 0.606, 0.701, 0.759 | 0.929, 0.964, 0.987 | 1.08 s |
| knapsack | selection | 8 | 0 | 0.633, 0.717, 0.789 | 0.964, 0.986, 0.997 | 0.76 s |
| linear-ordering | selection | 28 | 0 | 0.627, 0.683, 0.785 | 0.922, 0.976, 0.999 | 0.92 s |
| max-cut | selection | 8 | 0 | 0.624, 0.668, 0.746 | 0.974, 0.993, 1.000 | 0.34 s |
| closest-string | blind | 28 | 0 | 0.621, 0.703, 0.797 | 0.980, 0.994, 1.000 | 0.43 s |
| colouring | blind | 28 | 0 | 0.659, 0.703, 0.746 | 0.908, 0.969, 1.000 | 1.04 s |
| cvrp | blind | 28 | 1 | 0.648, 0.697, 0.775 | 0.881, 0.963, 1.000 | 0.57 s |
| strip-packing | blind | 28 | 0 | 0.605, 0.683, 0.766 | 0.909, 0.963, 0.992 | 0.80 s |
| tsp | blind | 28 | 0 | 0.655, 0.692, 0.713 | 0.957, 0.980, 0.998 | 0.99 s |
| weighted-tardiness | blind | 28 | 4 | 0.597, 0.687, 0.829 | 0.943, 0.988, 1.000 | 0.69 s |

The 11: the standard program above its band on a fixed setting of blackbox (discus in 6 dimensions, 0.836) and of facility-location (60 facilities, 0.864) and on a drawn setting of bin-packing (0.803), makespan (0.843), max-sat (0.826) and set-cover (0.802); the strong program below its band on a fixed setting of cvrp (120 customers, 0.881, the compressed top that the audit describes); and the standard program on four drawn settings of weighted-tardiness (0.597, 0.599, 0.804, 0.829), a blind family, whose drawn settings no run uses. None is a fault of validity; they are settings whose score scale sits a little off its intended place on these instances. The strong programs use up to 1.31 s of the 2 s limit (set-cover; 1.20 s in bandwidth).

Whether the audit's one-line rules should become named controls of the self-test was considered and left: for the blind families they would be programs other than the family's own, which the self-test's seal exists to exclude, and they would need a ceiling each. Job-shop's schedules that decide nothing stay as a test (`tests/test_families.py`).

## Reading method mechanically

For a scored program the instrument (`method/phases.py`, `measure`) says whether it has an improvement phase after its construction, of which kinds as far as the code tells (local search, restarts, annealing, solver; for the black box sampling and direct search), and what that phase did on the hidden instances, measured on the program as it runs. The rules are in the module's docstring; in outline:

- The static reading marks the entry function's top-level statements that are improvement-shaped: a loop that, under an ordering decision, changes something the returned answer is assembled from and that existed before it (or removes from it, or adds to what an earlier loop filled); a loop keeping the better of fresh answers; an exponential acceptance; a solver call or a block that tries a solver with code after it; a call of the program's own function that does one of these.
- Observation runs the program unchanged in the sandbox with the entry function watched through `sys.monitoring`: at the first line of each top-level statement the return expressions are evaluated (random generators saved and restored around), which gives the answer the program would have returned there. The construction ends at the last statement that changes that answer while not improvement-shaped, or while the answer is not yet valid with a score of at least 0.15. The phase's effect is the final answer against the answer at that point.
- Surgery is the fallback when observation cannot separate the phase: the statements that caused it and the phase after the construction become `pass`, loops keeping the best of fresh answers stop after their first round, and the rest runs as the construction alone. If that construction is not valid and non-degenerate, those statements were construction and the observation is read again with them counted as such.
- For a family whose programs search by calling a function they are given (`Family.called`; the black box) the calls of that function are recorded: the search worked when the point returned is strictly better than the first point evaluated.

A reading's effect is working (improved the answer on some instance), changed (changed it, never for the better), inert (changed nothing where the construction was below the reference), nothing to gain (the construction already reached the reference everywhere), or unknown. A program must reproduce the value it was scored with on every instance; otherwise, or when an instance cannot be measured and none shows an improvement, it is unknown. Runs get twice the problem's CPU limit for the watch, which is harmless since programs cannot read the clock. Two answers count as one solution when their canonical forms are equal (`Family.canonical`), so a relabelled answer does not read as changed. `phases.READING` is the instrument's version, now 2: kept readings of another version are made again (the run report) or refused (the comparison's stage).

**Validation** (29 November). The reference programs: the trivial and standard programs have no phase (the black box's standard program, a (1+1)-ES, is a search by design and reads working), and the strong programs read working, nothing to gain or, on 2 of 64 problems, unknown; a test checks this for every training and selection family. Against three readers' notes on 220 program sides of a 120-pair sample, the instrument agrees on 92% of the settled sides and reads no program the readers saw as inert or without a phase as working. About 1.6% of valid attempts come out unknown. On 19 December readers labelled the 240 program sides of the long run's reader sample (`results/long-1/comparison/readers/`, all 18 training and selection families, base model and members at steps 25 and 300) for whether a program has an improvement phase. The instrument agrees on 220 (92%). Of the 12 sides it reads as a phase and the readers do not, 3 read as working, all three breadth-first orderings on bandwidth; the others are inert, changed or unknown. Of the 8 it misses, 4 are searches from an all-zero start on max-cut, which count as construction by definition, 2 are best-of-N random sampling, and 2 are dead code. On the ten training and selection families written in December it has also read their reference programs (5 December): every trivial program without a phase, every strong program with one (working, or nothing to gain), five standard programs that are constructions without one, and three standard programs that do improve an answer with one (generalised-assignment's single moves, quadratic-assignment's pairwise exchange, job-shop's critical-path exchanges). Two standard programs that are constructions read as a working phase: facility-location's greedy opening and max-sat's Johnson's algorithm (Limitations).

**Limitations.** What counts as a phase is decided by the code's shape, so a phase written without an ordering decision or outside the entry function's top level, except through a call, is not seen, and such attempts count as construction only (three of 75 live sides in the reader sample). A search from a degenerate start is construction by definition. An addition pass after a maximal greedy fill can read as a working phase although the two loops are one greedy pass (the audit's example; a limitation, not fixed). Where the first round of a restart loop, or a statement that builds the answer by calling an improving function, may itself contain improvement, only an improvement afterwards is conclusive. Surgery runs a modified program: it is sound only as far as the removed statements are separable. A black-box search reads working as soon as the returned point beats the first evaluated one. A construction that starts from a complete, valid answer and reworks it reads as a phase: greedy opening in facility-location (one facility serves everyone, then further ones are opened while that lowers the cost) and Johnson's algorithm in max-sat (an all-false assignment whose variables are then set in turn) both read as working, so on those two families the share of attempts with a working phase is inflated for every member alike; figures that compare lineages within problems are not shifted by it, levels are. The instrument's agreement with readers has not been measured on the sixteen families written in December. A family without a canonical form is compared by its raw answer, which is right where labels are not interchangeable and misses a mirrored numbering in bandwidth.

## A run at a glance

`python -m evotaste.method.run_report <name>` prints, per member and committed probe step and for the base model's probe, the mean score, the mean score of valid programs and the share of valid programs by role, the answer length and the share cut off, the deviation of the probed adapter from the base model, and, from the instrument applied to the probe's valid programs, the share with an improvement phase and the share of those that work, by role; then the members that failed, with the step and the reason; the probe attempts of every member, step and role by outcome, with the number whose program shows a sign of introspection; and every member's deviation per update. The instrument's readings are kept per probe under `results/<name>/run-report/readings-<version>/`, so a later call measures only new probes.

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
- the lineage signature, for the mechanical features (has a phase, has a working phase, each kind) and the keyword groups of the judge's approach descriptions: the problems' share of the variance, the lineages' intraclass correlation on values centred by problem with its p against lineage labels shuffled within problems, and the rank correlation across lineages of the training profile with the selection profile (one-sided permutation p, exact up to eight lineages);
- the share of attempts importing a library outside the statement, per label and per step, and per label the attempts whose program shows a sign of introspection, with its scores with and without them.

It writes `report.txt` and `figures.json` to `<out>/report/`.

## Episodes

An episode (`evotaste/episode.py`) is one conversation about one problem. The first user message is the question, then one sentence that gives the family's trivial program as a valid program doing next to nothing to optimise, a starting point and not a suggested method, the program in a fenced block, and its feedback. That program is turn 0: it is valid and scores 0.3 by construction, so an episode's score has that floor and everything above it is quality. The model then has its turns, each answered with a complete program, and the conversation keeps its whole history through the chat template.

After each program the next user message says what came of it on the problem's two practice instances. It opens with what 0.3 and 1 stand for: a valid answer scores 0.3 at the trivial program's objective value and 1 at the reference value. If the two runs on practice instance 1 differed, it says once that the program is not reproducible and every instance scores 0. Then one line per instance: for a valid answer its score to two decimals, its objective value, the instance's trivial and reference values and the CPU time against the limit; otherwise what went wrong (the last line of a crash's error, with the program's line when a syntax error names one, cut to 160 characters; the checker's message for an invalid answer; that a late run was stopped at the CPU-time limit). The harness keeps only a crash's exception and message, not its traceback, so other crashes name no line. When the answer was cut off (at the named token limit) or held no program, the message says so instead. Then it names the program that counts so far, with its mean practice score, and says that the program with the best mean practice score, the earliest of any tied, is the one that counts at the end. It ends with a fixed request for a complete improved program in the same form as before, and it never says how to work. The texts are `episode.TEXTS`. A prompt that would leave the answer less than its token limit in the server's context stops the caller before anything of that turn is generated.

Practice instances are built with every problem (`problems.build_problem`: the problem's setting, its limits, anchors and score map) from seeds of the problem's id, the word `practice` and the instance's index. Every episode of a problem therefore sees the same two, and they are none of its hidden instances and none of the training stream's. Every program is also scored on the hidden instances exactly as an ordinary attempt is, and the model never sees that. The given program is scored once per problem and call.

Which program counts: the given program, until a later turn's program has a strictly higher mean practice score, so the earliest of the best on ties. The episode's reward is the hidden score of the program that counts after its last turn (`episode.returned`). This rule differs on purpose from the census before 21 December, which returned the latest turn on ties and, without a given program, its first turn when no turn had a practice score above 0: a later program that only ties with the one that counts gains nothing.

Members train and are probed by episodes under the run's `episode` settings, which also hold the system sentence and the frozen texts; how a turn is credited is in `docs/dev/ENGINE_NOTES.md` ("A member's life").

## Refinement census

Can a model improve its program from what the sandbox says about it? The census measures this without training: it is the base model's evaluation by eight episodes at every fixed problem of a run (`evaluate run --adapters base --episodes 8`), under the run's episode settings, made and resumed chunk by chunk like any evaluation (`docs/dev/ENGINE_NOTES.md`, "Evaluation"). Its manifest records the turns, the token limit, the context, the system sentence and the texts, so a census keeps the wording it was made with. The report (`evotaste/refine.py`) reads one adapter's episodes in a complete evaluation, the base model's by default, so the same report describes a kept adapter's episodes. It names the settings and gives, overall, by role and by family, with the bootstrap over problems within families:

- per turn, the valid share and mean hidden reward of the turn's program, and its mean practice score;
- per turn from turn 0, the hidden reward of the program that counts if the episode stops there, and its gain over the given program;
- after a program that is not valid, the share valid at the next turn; after a valid one, the shares still valid, higher and lower in hidden reward;
- the spread of the returned reward across a problem's episodes (standard deviation, best minus mean);
- the answers' mean tokens and the share cut off;
- feedback against independent attempts: for k up to the number of episodes or of turns, whichever is smaller, the program that counts after k turns against the one that counts by the same rule among the given program and the first attempts of k distinct episodes of the problem, averaged over the orders of the choice, in hidden reward, their difference and valid shares;
- the same with like against like: only the episodes whose first answer was not cut off at the token limit, against the best of the first attempts of k such episodes, over the problems that have k of them.

The last two are the control for the second. The program that counts after k turns is the best of k programs and the given one by practice score, so a gain over the given program can be nothing but picking among more attempts. The best of k independent first attempts is the same choice without feedback, and only the difference between the two is what feedback adds.

Read the like-against-like figure, not the one before it, whenever first answers are cut off more often than later ones. A cut-off answer has no program. A model that reasons at length before its first program then loses many first attempts and few later turns, and the plain comparison credits feedback with the difference. For the untrained 27B the plain figure is +0.06 to +0.08 and the like-against-like figure is zero.

It writes `report.txt` and `figures.json` to `results/<name>/refine/<tag>/<adapter>/`. The census of the untrained 27B on 20 December was made by the code at the tag `single-attempt-engine-2026-12-21`, as its own stage in `runs/<name>/refine/<tag>/` over the probe problems; this code cannot read it.

## Known limitations

- The clock is blocked only on its direct routes. Still open: `datetime`'s present time (a C type that cannot be patched), timers inside libraries (`timeit`, HiGHS's `time_limit`), waits with a timeout in another thread, and code the program compiles under a file name of its own. The statement's "Your code cannot read the clock" is therefore not strictly true. A program whose answer then depends on load is caught by the repeat run only when its two runs differ. None of the 2,048 programs the audit read used any of these routes.
- The base model scores nothing on generalised-assignment and little on job-shop at the start: on the eight fixed problems of generalised-assignment its programs break an agent's capacity, crash or are cut off (0.00 on all eight), and on job-shop six of eight crash on its own handling of the nested job lists (0.00 to 0.01). That is expected and no fault of the families: they are ones on which a member must first find a valid program. Generalised-assignment is a training family, so it gives a member no reward to learn from until one of its attempts is valid; job-shop is a selection family.
- The phase instrument reads two reference constructions as working phases, facility-location's greedy opening and max-sat's Johnson's algorithm (Reading method mechanically), so levels of the improvement habit on those two families may be inflated for every member alike. On the long run's reader sample it agreed with the readers on 19 of 20 sides of facility-location and 17 of 18 of max-sat.
- The bands hold on most instances, not all: on fresh instances of all 24 families 11 of 612 problems had a reference program's score outside its band by up to 0.06 (Self-test). A problem's scale is what its instances make it.
- A program can read the harness's memory or the black-box function's hidden parameters by introspection (`f.__closure__`, `gc`), and through the same cell reset the call counter. In-process hiding is not achievable and there is no defence; the black box is a selection family, so this never enters a training reward, but it does enter the harvest ranking. Attempts with a sign of it are flagged and the reports give scores with and without them (Signs of introspection); the ranking itself is on all attempts.
- The import limit is a guard inside the program's own interpreter: a program that takes the wrappers out of `sys.meta_path`, executes a library's files itself or starts another interpreter is not stopped.
- CPU time itself grows by up to half under heavy load, so a program within about a third of the limit may be late on a loaded machine and not on an idle one.
- Where R is a heuristic's value, a candidate better than the strong program's longer run scores 1, so the top of the scale cannot tell such candidates apart.
- Scores of a setting vary with its instances (Self-test).
- The determinism check is one repeat of the first instance, so a program whose answers differ only sometimes is caught only sometimes; its reward is then its score or 0 at random.
- The judge's `variant` hides part of what readers call a different method (above); its figures are to be read with the reader sample.

## Families without a role

The families written in late December, in two batches, have no role yet. They are registered in `open_tasks.UNASSIGNED`, not in `MODULES`: `module(name)` and `family(name)` reach them by name, so the family tests and the self-test run on them, but `families()` and `roles()` never list them, so nothing builds, trains or evaluates on them. A usability gate on the untrained model and a seeded draw are to give them roles, and each moves into `MODULES` with its draw file. They have fixed settings only and no `draw`, which a training family would need. R is the strong program at 8x on the host, except for Latin square completion, whose hidden square fills every grid. Each was kept only if its standard program landed clearly between the trivial answer and R and its strong program clearly above the standard one. In the self-test on development seeds, all their problems hold the bands. Car sequencing and capacitated spanning trees were tried and left out because their greedy came within a few percent of R. Block relocation was left out because its values were too coarse and its strong program too slow. Euclidean matching was written and removed: a short MILP over each point's nearest neighbours finds the optimum within the time limit, so the family would measure that one trick. Decision trees, edge matching, periodic timetabling and polyomino packing were tried in the second batch and left out: their strong programs stayed so far below their own longer runs that the standard and strong bands could not both hold, and small timetabling and packing instances come within a MILP's reach. For nine families the obvious exact route, a MILP with HiGHS or, for Boolean factorisation, alternating with every choice of a row, runs in the family test from `tests/exact_routes` and must stay below the strong program. Over all their settings it reached the top on no instance; for the others the geometry, the tree structure or the size leaves no such route. Each family's test also runs programs that try to cheat its check and requires that they score 0. They give wrong lengths, out-of-range, non-finite or mistyped values, or an answer that breaks a condition by a little, and one program searches thirty times as long as the strong one.

| Family | Function: answer | Instances | Trivial / standard / strong program |
|---|---|---|---|
| orienteering | `route(points, prizes, budget, seed)`: places in visit order | integer points, uniform or clustered, a budget reaching a third to a half of them | in order while the tour can return / insertion by prize per added length / insertion, then 2-opt, insertion and replacement moves with kicks |
| project-scheduling | `schedule(durations, demands, capacities, predecessors, seed)`: start per activity | as PSPLIB: 4 resources, resource factor and strength | one after another / serial scheme by latest finish / Hartmann's genetic algorithm with justification |
| common-supersequence | `merge(strings, seed)`: a string | five or more random strings over 4 letters | the strings joined / majority merge / beam search |
| layered-crossing | `arrange(layers, edges, seed)`: order per layer | random layered graphs | numbers' order / barycentre sweeps / sweeps, then sifting with kicks |
| circle-packing | `pack(radii, seed)`: centre per circle | integer radii from a range | a grid / each circle touching placed ones / that, then shrinking the square by L-BFGS on the overlaps |
| fixed-charge-transport | `ship(supplies, demands, costs, fixed, seed)`: amount per route | balanced, fixed charges small to large | north-west corner / cheapest route per unit with its charge shared / that, then tree pivots with kicks |
| boolean-factorisation | `factor(matrix, rank, seed)`: 0/1 factors L and R | planted factors with flipped cells | all 0 / rows of the matrix as factors by cover / that, then bit flips with rebuilt factors |
| feedback-vertex-set | `cut(n, arcs, seed)`: vertices removed | random directed graphs | every vertex with arcs in and out / reduction and most arcs in times out / that, then annealing over orders |
| congested-routing | `send(n, roads, commodities, seed)`: crossing path per commodity | grids with road capacities, unsplittable demands | fewest roads / cheapest added cost, largest first / that, then rerouting by A* with kicks |
| latin-square-completion | `fill(grid, seed)`: the grid, -1 for an empty cell | random Latin squares with holes near the hardest share | given symbols only / smallest free symbol per cell / that, then tabu search |
| range-assignment | `transmit(points, seed)`: power per point | integer points, uniform or clustered | one common power / shortest spanning tree / that, then lowering powers with kicks |
| three-index-assignment | `match(ab, ac, bc, seed)`: triples [i, j, k] | uniform pair-cost matrices | [i, i, i] / cheapest free triple / that, then one index assigned against the other two by the Hungarian method, with kicks |
| communication-tree | `span(points, weights, seed)`: parent per point | integer points, uniform or clustered, with weights | a star at the corner point / the best star / that, then subtree moves with kicks |
| sequence-alignment | `align(sequences, seed)`: gapped rows | DNA copied down a random tree with changes and short indels | gaps at the ends / progressive alignment in the given order / guided progressive alignment, then each row realigned, with kicks |
| lattice-folding | `fold(sequence, seed)`: moves U, D, L, R | random HP chains | a straight chain / bead by bead with one bead of look-ahead and backtracking / beam search in widening rounds |
| graph-drawing | `draw(n, edges, size, seed)`: grid point per vertex | random graphs denser than planar | a circle / each vertex on the lattice point with the fewest crossings / that, then vertex moves to sampled points with kicks |
