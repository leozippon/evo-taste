# Project log, 21 December 2026

## The next phase moves to Zenith

The user approved the build, the new families and the training pilot of [the refinement-run proposal](../design/refinement-run-proposal.md), and moved the phase to the Zenith platform with three instructions: prefer low-priority jobs and keep card-hours lean, scale the model and the data up where it makes sense with a small pilot first, and store data in a shared dataset directory under `lzp` only if the platform's rules allow it, otherwise in personal storage.

The proposal was revised accordingly. The population returns to sixteen members, the new families rise from sixteen to twenty-four, every member trains in a low-priority job of its own on one card, and the model and the size of the long run are checked in again after the pilot.

## What the platform allows

Read from the wrapper's rules in `~/compute` and from the platform's own description of its interface.

- **Jobs.** This account may submit low-priority training jobs only. They cost no card-hours, have no limit on the number of cards per user, and can be stopped at any moment. A job has no login. Its log is read through the interface, at most 1,000 lines, so a job writes its real output to storage.
- **Cards.** A100 with 80 GB in jobs of one, two or four cards. A second pool has cards with 96 GB in jobs of four or eight, on storage that is separate from ours.
- **Machines.** A development machine is charged to a weekly allowance of 168 card-hours that the user's other projects share. At most two cards at a time.
- **Storage.** Personal storage has a hard quota of 100 GiB, of which the user's other projects hold 71 GiB today. The published dataset disk is read-only for this account and publishing to it is an administrator's act. The platform's public area is mounted on every machine and job and is writable by everyone. The wrapper's rules forbid personal code, data and weights there, and no platform notice was found that says otherwise, so nothing of ours goes there.
- **Models on the published disk.** A 27B with the same architecture settings as ours, and larger models of the same family: a mixture-of-experts model of 122 billion parameters with 10 billion active, in 8-bit form 118 GiB.

## Setting up

- **Creating a machine.** The wrapper's documented fields are out of date against the platform's current interface. Eight requests were rejected before any machine was created: explicit mount flags and the storage mode `personal` are refused for interface tokens. The mode `auto` is accepted. The small CPU machine type had no free capacity, so the setup machine has one A100. A timer stops it after six hours.
- **A mistake of mine.** To see whether an unprivileged user could write to the public area, I ran a test that itself wrote: it created an empty file named `.x` there. I removed it about two minutes later. Nothing else of ours was written to the public area.
- **Driver.** The cards run driver 535 with CUDA 12.2. Our environment's CUDA 13 build sees the card once the compatibility libraries shipped in the image are on the library path.
- **Sandbox.** The containers forbid every kernel namespace, so the local sandbox cannot run there. A second sandbox is being built for such containers: an unprivileged user, a changed root directory, and a filter on system calls, with the same limits and scoring. Because the public area is writable by everyone, it must also keep a program from creating any file outside its own scratch directory.

## What the setup measured

The procedure and the full figures are in [dev/ZENITH_NOTES.md](../dev/ZENITH_NOTES.md).

- **Second sandbox.** Committed and tested as root on the platform. Over the four reference programs of 159 problems, every status is the same under both sandboxes. Four rewards of 636 differ in their last floating-point digits, all on the black-box family, and the same programs run without any sandbox on the platform match its sandbox exactly, so the processor causes the difference. One gap is recorded: the total size of a program's scratch directory has no cap beyond the file-size and time limits.
- **Environment.** 9.4 GiB on personal storage, installed from the lockfile's exact hashes through a mirror the platform can reach. The code is deployed as an export of a commit with its hash in a file.
- **Storage.** 19.4 GiB of the quota are free after the environment.
- **Weights.** Ours is the public `Qwen/Qwen3.8-27B-FP8`. The 27B on the platform's published disk is another model and shares no weight file with it. ModelScope serves ours without credentials in about an hour, and its weight files match ours by hash. At 28.8 GiB it does not fit the free quota.
- **One card.** Server and trainer cannot be loaded together on 80 GB. Alone, the trainer takes a row of 28,672 tokens at 63 GiB and 37 s with the exact gradient, so the longest rows fit as the code is. The server alone generates 1,331 tokens per second for 96 conversations when it has 36 GiB for its cache, against 810 with the 8 GiB it had beside a trainer. A step on one card comes to about 3 minutes of server start, 30 of generation and 13 of training.
- **Queue.** The first smoke job waited 1 hour 50 minutes for a card. The platform's reasons were that low-priority work had no share of the zone and that standard jobs come first.
- **The first smoke job failed, by our own fault.** It ended after five minutes with its log unreadable through the platform. Its output on personal storage showed exit 127: the submit tool had passed its own `--gpus` option into the job's command, because the option followed the job's name as the usage says. The tool now splits its arguments from the job's command at the separator, with a test. The failure also proved one thing: a job mounts personal storage and runs our wrapper from it. The job was submitted again at 18:25 UTC.
- **The second smoke job passed.** It waited 1 hour 43 minutes, ran nine minutes and succeeded. A job runs as root with the same capabilities, kernel, driver and mounts as the setup machine. In it the second sandbox passed its tests, the reference programs of one family scored as they should, the card worked through the compatibility libraries, and the server loaded a model and generated. A job has 172 GB of memory-backed space, which is where the pilot's jobs will hold the weights.
- **Card-hours.** The setup machine ran for about five and a half hours.

Two slips by the setup developer on the machine, both without effect: a search by file name that listed directory names in the public area and in other projects' personal directories, and a process kill by pattern instead of by number that matched only its own shell.

## The engine design

The first engine developer read the code and proposed a design, which I approved with these decisions. A usage limit then stopped it before it changed any file, and a second developer builds from the same design.

- An episode core shared by training, probes and evaluation. The census becomes an evaluation of the untrained model, and its own stage goes.
- One rule for which program counts: a program counts until a later one beats it on the practice instances, the given program included. The census took the latest on ties. On its data the change moves the mean episode score from 0.6841 to 0.6840.
- One member per process on one card, with the server and the trainer taking turns. The worker that drove many members in lockstep and the two-card layout go.
- One commit point per step. A stopped member resumes at its last finished step, and the step in flight is drawn again under the same seeds. It is not bit-identical, because the server reproduces draws only approximately and a program near the time limit can be late on one run and not the next. Nothing of an unfinished step survives.
- A member needs 2.8 GB to resume: 0.93 for its adapter and 1.87 for its optimizer. Only one such state is kept per member, and adapters for later evaluation only at the steps the configuration names.
- The finished runs are not readable by the new code. The tag `single-attempt-engine-2026-12-21` marks the last state that reads them.

## Families

The first twelve new families are committed with the two corrected statements: orienteering, project scheduling, common supersequence, layered crossing, circle packing, fixed-charge transport, Boolean factorisation, feedback vertex set, Euclidean matching, congested routing, Latin square completion and range assignment. On the development seeds the greedy programs score 0.60 to 0.80 and the strong ones 0.91 to 1.00. They hold no role until the gate and the draw. The second twelve are being written.

An independent audit attacked the twelve with programs of its own.

- **The checks held.** No answer that breaks a stated condition scored above 0 in about 20,000 fuzzed cases per scorer against brute-force checkers, and every generator is a pure function of its seed.
- **Three families cannot tell good programs apart and are being repaired or removed.** Latin square completion told the model that its grids are permuted cyclic squares, and a 45-line algebraic solver scored 1.000 on all 32 instances. Euclidean matching is solved exactly within the time limit by a 25-line integer program, and its reference was up to 16% above the optimum. Boolean factorisation's reference is the planted value, which its strong program reaches on every instance.
- **Programs can use an exact solver.** SciPy's integer-programming solver is importable in the sandbox. Every family is now also attacked with the obvious exact formulation, and sizes are chosen so that it does not reach the top within the limit.
- **One reference value depended on the processor.** Circle packing's reference changed with the BLAS kernel, twice by about 0.3%. The kernel is now pinned where problems are built, and the platform check compares reference values between the two machines.
- **Shared methods.** Layered crossing and feedback vertex set share their method with linear ordering, a selection family. A rule added to the proposal keeps such families out of the blind draw.

By the evening twenty new families were committed.

- **Repairs.** Latin square completion now draws random squares by Jacobson and Matthews's walk and says nothing of how. Euclidean matching is removed. Boolean factorisation has a higher rank and more noise, and its reference is no longer the planted value. Common supersequence lost two settings that a table could solve.
- **Second batch, five families.** Three-index assignment, communication tree, sequence alignment, lattice folding and graph drawing.
- **Third batch, four families.** Maximum parsimony, target set selection, pairwise coverage and low autocorrelation.
- **Kinds removed.** Decision trees, edge matching, periodic timetabling, polyomino packing, syndrome decoding and rectangle cover were written and removed, and best-subset regression and discrete tomography were given up after a probe. In each the scale could not hold a greedy program at 0.6 to 0.8 and a strong one above 0.9 together, or the strong program already equalled its long run.
- **Exact routes.** Eleven families are held against an exact method in the test suite, an integer program where one exists. None reaches the top on any instance within the limit.
- **What a count means.** Kinds are getting harder to find, so the proposal now says about twenty-four and counts what passes. A fourth batch looks for kinds whose answer is a sequence of operations, a form the training families do not have.
- **Second audit.** An independent auditor is attacking the nine families not yet audited and the three repaired ones, and grades for all twenty how far a family's method is shared with a training or selection family. Only a family graded strong is kept out of the blind draw. The blind result will also be reported apart for families graded none or weak.
- **A relabelled commit.** A developer amended a commit just after another developer had committed, which gave the other's engine commit the wrong message. The original commit was restored and the six local commits above it re-parented, with no file changed and nothing pushed in between.

The second audit came back at night.

- **Checks and seeds held again.** Each of the twelve scorers was fuzzed on 3,000 cases against a brute-force checker without a mismatch, and instances and reference values were the same under three hash seeds and two kernels.
- **The three earlier repairs hold.** Latin square completion shows no trace of the cyclic construction, and neither the old attacks nor new ones reach the top of it, of Boolean factorisation or of common supersequence.
- **Four families need repair.** A 51-line program beats target set selection's reference on every instance, by up to 36%. A 50-line force-directed program beats graph drawing's strong program on every problem. Lattice folding's top is flat on seven of eight settings. Three-index assignment's smallest setting is flat. Boolean factorisation's planted factors are better than its reference on most instances, so the reference becomes the smaller of the two.
- **Five rest on attacks that were not close.** For communication tree, sequence alignment, maximum parsimony, pairwise coverage and low autocorrelation the auditor's own programs stayed well below the strong ones.
- **Grades of shared method, all twenty.** None is strong. Nine are moderate: orienteering (travelling salesman), project scheduling (flow shop), layered crossing and feedback vertex set (linear ordering), Boolean factorisation and low autocorrelation (max-cut), Latin square completion (colouring), target set selection (set cover), pairwise coverage (max-sat). Eight are weak: circle packing, fixed-charge transport, congested routing, range assignment, three-index assignment, communication tree, graph drawing, maximum parsimony. Three are none: common supersequence, sequence alignment, lattice folding. By the rule fixed beforehand every family that passes the gate enters the draw, and the blind result is also reported for the none and weak ones alone. The first audit had called layered crossing strong on a looser reading. On the fixed scale it is moderate, nearly strong within a layer.

The repairs followed, and the writing of families ended at nineteen.

- **Target set selection** has a strong program built on the auditor's idea and beyond it, on graphs of 250 to 600 vertices. The auditor's program now scores 0.90 to 0.98 and reaches the reference on none of 32 instances.
- **Graph drawing** starts its strong program from a force-directed layout. The auditor's programs now score 0.93 to 0.96 and reach the reference on 2 of 32.
- **Lattice folding is removed.** On chains of 150 to 300 beads a beam search still reached the reference on 18 of 32 instances.
- **Three-index assignment** has a larger setting in place of the flat one.
- **Boolean factorisation** takes the smaller of the long run's value and the planted factors' error as its reference, which is the planted value on most instances. Four settings changed and the scale widened to keep the bands.
- **The fourth batch yielded nothing.** Token swapping was written and removed. Shortest linear programs, smallest grammars, the firefighter problem, a reversed cellular automaton and addition chains were given up on a prototype: the greedy is within a few percent of the best, or the outcome is all or nothing, or a second of search is far from enough.
- **The count.** Thirty-five kinds were tried, nineteen stand. With two in three blind that is about twelve blind families if all pass the gate, against the sixteen first planned and the six of the long run. The proposal says so.
- **One more attack.** The auditor re-attacked the three families whose strong program or reference had changed, and confirmed the developer's figures for its earlier programs.
- **Graph drawing is sound.** A new annealing attack reached the reference on no instance, and the reference did not change across hash seeds, kernels or instruction sets on the local machine.
- **Boolean factorisation is removed.** It failed a third time: a textbook method in 54 lines scored 0.98 and more everywhere and reached the reference on 29 of 64 instances. Where a routine method recovers the planted factors, the top of the scale tells nothing.
- **Target set selection got a last repair under a rule fixed beforehand.** A new 44-line program, reverse deletion from the full set, had beaten the reference by up to 38% on preferential-attachment graphs. The strong program now alternates both kinds of restart, and all eight settings are uniform random graphs, because reverse deletion stayed too strong on attachment and geometric graphs. Neither attack, nor the second at five times its budget, now reaches the reference on more than one of eight instances of a setting, and they beat the strong program on 4, 6 and 11 of 64. The rule was at most a quarter and at most half.
- **Eighteen families stand**, of thirty-five kinds tried: orienteering, project scheduling, common supersequence, layered crossing, circle packing, fixed-charge transport, feedback vertex set, congested routing, Latin square completion, range assignment, three-index assignment, communication tree, sequence alignment, graph drawing, maximum parsimony, target set selection, pairwise coverage and low autocorrelation. Target set selection's last repair was checked by the developer with the auditor's programs and not attacked independently again. The gate's share of episodes at the top is the remaining check on it.

## The gate's thresholds

The usability gate decides whether a family can tell models apart, from the untrained model's episodes on it. Its thresholds are now in the proposal, set before any model has run on a new family.

A reader computed four numbers per family from the finished 27B census of the twelve training and six old selection families (72 problems, 576 episodes, headline 0.684 reproduced): the share of episodes that end at the given program, the share that end at the top, the spread of episode scores within a problem, and the share of valid programs at their problem's most common score. Bin packing, which an earlier reading had called flat, stands apart on the last two: a spread of 0.03 against 0.07 and more, and 94% of valid programs at one score against at most 56%. Job shop and generalised assignment have the most episodes at the given program, 66% and 59%, and are otherwise spread. The thresholds sit in the gaps: at most 75% at the given program, at most 50% at the top, a spread of at least 0.05, at most 75% of valid programs at one score.

## Work under way

The engine build, the fourth batch of families, the second audit, and the readiness job on Zenith.

On Zenith the job tooling passed its exercise against the real platform. A supervisor kept two stand-in members alive as jobs, resubmitted the one that failed on purpose, and ended when both were done. One-card jobs waited two to nine minutes in the evening against nearly two hours in the afternoon. With the pinned kernel the reference values and the reference programs' scores of 272 problems in 34 families are the same on both machines.
