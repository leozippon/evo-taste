# Project log, 29 November 2026

## Approaches census

The last inference-only measurement of the method census (`evotaste/approaches.py`; report `results/method/method-2/approaches/analysis/report.txt`). 600 of the 1,800 items, drawn by domain only (math 300, code 180, logic 120). Each model is shown the plain problem, asked to name up to three different methods without solving, and then solves the problem by each named approach, one sample each; no solution is ever shown. The judge is the same as in the method census, so its "different" is generous by about the same factor (readers confirmed 38% overall, 53% in code); the reader sample of this stage has not been labelled.

| | 1.7B | 4B | 27B |
|---|---|---|---|
| Approaches named per problem | 3.0 | 3.0 | 2.9 |
| Accuracy by a named approach, against plain attempts | 0.409 against 0.400 | 0.669 against 0.692 | 0.697 against 0.731 |
| Difference | +1.0 (−1.1 to +3.2) | −2.3 (−3.9 to −0.6) | −3.4 (−5.2 to −1.9) |
| Problems with two correct guided solutions judged different | 2.5% | 9.7% | 24.2% |
| — math | 1.3% | 4.7% | 14.3% |
| — code | 5.6% | 23.9% | 49.4% |
| — logic | 0.8% | 0.8% | 10.8% |
| Guided solutions that mention having been told an approach | 1.6% | 15% | 30% |

- For the 27B the first approach it names is the method of its plain attempt in 84% of math problems, 69% of code problems and 96% of logic problems: the default method is what it thinks of first.
- Solving by a named approach costs the larger models 2 to 3 points on average, 6 to 7 on problems they have mastered (some named approaches do not work), and gains nothing reliable on their sweet-spot problems (+4, interval −2 to +10, for the 27B).
- Really different correct solutions to one problem can be had from the 27B for about half of the code problems by the judge's count, perhaps a quarter by a reader's, and for few math and logic problems (14% and 11% by the judge, a third of that by a reader).
- Without a solution shown, 70% of the 27B's guided solutions read as ordinary answers, against 19% of its alternatives in the smoke run.

Reader check of this stage (three readers, 120 pairs; labels in `results/method/method-2/approaches/reader-labels/`): judge and readers agree on 71% (kappa 0.56; code 0.75, logic 0.54, math 0.38). As before the judge is the generous one: its "same" is confirmed in 39 of 40 pairs, its "different" in 22 of 40 (64% in code, about half in math and logic, 5 of 13 for the 27B's pairs). Scaled accordingly, the 27B reaches two really different correct solutions on roughly an eighth of problems: about a third of the code problems and 6 to 7% of the math and logic problems. The readers again note that an announced approach is often not the one carried out, and that in code most differences are implementation variants of one algorithm.

Together with the method census and the rescue census, the inference-side picture at three sizes is complete:

1. Of its own accord a model solves a problem the same way each time: two correct attempts differ in method in 1 to 3% of cases at 1.7B, 4B and 27B alike.
2. Models sixteen-fold apart in size use the same method more than nine times in ten.
3. Size adds the ability to produce another method when asked. At 27B it exists for about half of code problems and for a small minority of math and logic problems.
4. Another method is not a better one: solving by a self-named approach is slightly less accurate than the default, and after a failed attempt a different method does no better than a fresh plain attempt.
5. Being shown one's own failed attempt costs 12 points at every size.

For the thesis this means that training on a model's own attempts has no variation of method to select from, whatever the size up to 27B; that the variation of method which can be induced lives in code; and that inducing it has no accuracy to gain on these problems, where every correct method earns the same reward.

## Pilot G, phase 1

The four parents reached step 12 between 00:30 and 01:30. The base model's evaluation for the method comparison (`g24base`, 941 selection items, two samples) was started on GPUs 2 and 7 at 00:44, in the gap before phase 2.

Phase 1 in figures (unseeded 27B lineages, centred rule, 24 × 4, learning rate 3e-4, 12 steps):

| Lineage | Probe accuracy, step 0 → 12 | Probe answers cut off, 0 → 12 | Deviation at step 6 / 9 / 12 | Tokens generated per step, first → last |
|---|---|---|---|---|
| g1 | 0.710 → 0.715 | 7.0% → 0.8% | 0.06 / 0.05 / 0.35 | 141k → 92k |
| g2 | 0.722 → 0.724 | 7.6% → 4.8% | 0.06 / 0.08 / 0.13 | 149k → 56k |
| g3 | 0.716 → 0.714 | 8.4% → 0.3% | 0.05 / 0.06 / 0.16 | 136k → 38k |
| g4 | 0.771 → 0.744 | 7.6% → 0.8% | 0.05 / 0.09 / 0.28 | 126k → 30k |

- What twelve steps of plain training taught every lineage is to finish: answers shrink to between a quarter and two thirds of their length and almost none is cut off any more. Accuracy on the probe set does not move (each probe is one sample on 357 items, about ±2.4 points).
- Deviation from the base model was steady near 0.05 to 0.09 until step 9 and then took off in three of four lineages, to 0.13 to 0.35 at step 12, more than the 1.7B reached in 90 steps. The learning rate of 3e-4 is too high beyond the first ten steps.

Phase 2 was therefore started at 1e-4 for both arms: `gN-pln` (plain) and `gN-own` (taste-shaped reward toward the member's own direction, strength 0.25), each cloned from step 12 and trained to step 24. Lineages g1 and g2 started on GPUs 1 and 5 at 00:48; g3 and g4 start on GPUs 2 and 7 when the base model's evaluation there has finished.

## Next direction under preparation: open tasks

The census says that on problems with one correct answer there is no variation of method for training to act on, and no reward for a second method. The thesis needs tasks on which the method is a free choice with consequences. As a feasibility check, with no training and no commitment, a small set of open-ended programming tasks is being built (`docs/dev/OPEN_TASKS_SPEC.md`): problems that ask for a program, have no single correct answer and are scored by the quality of what the program returns on hidden instances (packing, routing, scheduling, covering and similar). The same instruments will then measure whether a model's own attempts at such a task differ in method, whether they differ in score, and whether the method explains the score. A third of the task families are held back from the start.

## Pilot G: the consistency limit and a far-moved member

At 01:5x and 02:09 the worker for `g1-pln, g1-own, g2-pln, g2-own` stopped at `g1-pln`'s step 13: the sampler/trainer consistency check read 0.0037 per token (summed measure) against the 27B's limit of 0.003, at a deviation of 0.41. The limit had been set on barely trained adapters.

Re-serving five adapters and scoring 48 answers each showed that the gap of a correctly served adapter is a noise floor of about 0.0008 plus about 0.7% of the member's deviation, with the same sign in parent and both arms; serving the base model in place of the adapter gives a gap of 1.1 to 1.4 times the deviation. So the members were sampled correctly and the limit must scale. New limits for the 27B: 0.003 + 0.025 × deviation for the summed measure and 0.03 + 0.04 × deviation per token, a factor of 2 to 4 above the worst correctly served case and far below a swap. The frozen configuration of the running pilot was migrated by a recorded command that can change only these limits and memory settings. Both workers were restarted at committed steps (13 and 16) and lost none; the pair on GPUs 1 and 5 stood for about 50 minutes.

Also fixed on the way: the evaluation launcher now requires an explicit list of cards (it would have placed shards on any free card of the machine), and the paired analysis accepts a run without stance contexts.

## Morning chain

An unattended chain (`logs/pilot-g/orchestrate-morning.sh`, cards 1, 2, 5, 7 only) runs the open-task census on GPU 7 as soon as the g3/g4 pair has finished, then the evaluation of the eight clones and the base model (`g24`, 941 selection items, one sample, four shards), a deviation pass, and the method comparison of members.

## Pilot G: a second overnight failure, in the verifier pool

From 05:04 the worker for `g3-*` and `g4-*` completed step 24 for two members, generated their final probes and died scoring them (`BrokenPipeError` in the verifier pool), four times in a row under the supervisor. Cause: the pool's verifier processes are started with a parent-death signal, which on Linux follows the thread that started them, not the process. The overlapped worker started a new sampling thread for each stretch of steps; on a resumed worker the first scoring happens in that thread, so the pool's processes belonged to it and were killed when it ended before a probe. Phase 1 was spared because its step-0 probe had created the pool from the main thread. Fixed at both ends: the worker keeps one sampling thread for its whole life, and both pools replace a process found dead when a job is due for it. The list was paused from 05:52 until the open-task census released GPU 7; all members stayed committed at step 23. The g1/g2 worker was moved onto the fixed code at a checkpoint before reaching its final probe.

## Open-task census: results

Run `open-1` (06:03 to 07:01 on GPU 7; report `results/open-tasks/open-1/analysis/report.txt`). 64 problems of eight open families (bin packing, black-box minimisation, multi-dimensional knapsack, makespan scheduling, maximum cut, p-median, weighted set cover, Steiner tree), eight parameter settings each; four families are held back and have no code (colouring, capacitated routing, strip packing, travelling salesman). Each problem asks for a program that is run on four hidden instances and scored between 0 and 1 by the quality of its answers: a trivial valid program scores 0.3 by construction, a standard heuristic 0.64 to 0.80, a strong one 0.93 to 1.0. Eight attempts per problem by the 4B and the 27B, thinking disabled. The judge is the method judge with a definition of method for programs (the algorithmic strategy that produces the answer); its verdicts on 150 swapped repeats agree in 91% (kappa 0.86). Reader labels are being collected.

| | 4B | 27B |
|---|---|---|
| Attempts that run and return a valid answer | 77% | 57% |
| Attempts cut off at 4,096 tokens | 8% | 28% |
| Mean score, all attempts | 0.40 | 0.40 |
| Mean score of valid attempts | 0.52 | 0.71 |
| Best of eight attempts | 0.64 | 0.80 |
| Spread of score among a problem's valid attempts (SD) | 0.11 | 0.09 |
| Problems whose valid attempts span more than 0.1 in score | 83% | 54% |
| Two valid attempts use a different method (judge) | 27.6% (20.5 to 34.7) | 27.2% (19.6 to 35.6) |
| Variant or different | 53% | 85% |
| Score gap of a pair: different method against same method | 0.19 against 0.03 | 0.16 against 0.11 |
| Best attempt is not of the most common method | 16% of problems | 19% of problems |

Across models, the 4B and the 27B use different methods on 47% of problems, and the 27B's valid attempt scores higher on 63% (lower on 13%).

By the judge's descriptions, most programs are a constructive greedy rule and nothing more; a minority add an improvement phase (local search, exchange, restarts). For the 4B that minority is 16% of valid attempts and scores 0.10 higher than its construction-only attempts at the same problem (12 of 14 problems). For the 27B it is 51% and the advantage is smaller and uneven (+0.04; large for p-median, set cover and knapsack, absent for bin packing and scheduling). Even the 27B's best attempts sit near the standard heuristic, well below the strong reference.

Reading: on open tasks the three things the thesis needs and single-answer problems lack are all present. A model's own attempts differ in method about ten times as often as on single-answer problems (27% against 2 to 3% by the same judge). The attempts at one problem differ widely in score, so a reward can tell them apart. And the method is part of what makes the difference, along a line that is not specific to one problem: whether a program stops at a construction rule or goes on to improve its answer.

Limits of this census: 64 problems and about a hundred judged pairs per model; a quarter of the 27B's attempts are lost to the token limit; method differences for the 27B's pairs do not yet show a clear score consequence; the families are all heuristic optimisation; nothing was trained.

Reader check of the open-task judge (three readers, 120 pairs; `results/open-tasks/open-1/reader-labels/`): judge and readers agree on 76% (kappa 0.64). Here the judge is not the generous one. Readers confirm 33 of its 38 "different" verdicts, and call different another 14 of the 45 pairs it called variant, mostly a construction rule alone against the same rule followed by a search, which the readers count as a different method and the judge as a variant. For spontaneous pairs, readers confirm 69% of the judge's "different" and find a difference in 21% of its "variant" and none of its "same"; scaled accordingly, two valid attempts by one model use different methods in about a quarter of pairs for the 4B and three in ten for the 27B, against 1 to 1.5% on single-answer problems.

The readers, who judged the programs by what they compute, also report that a good part of the models' improvement phases do nothing: local-search loops whose acceptance test can never fire after the construction they follow, refinement steps that are never applied, a solver call that fails silently and falls back to a random answer. The intention to improve an answer is more common than a working improvement.

## Reading method mechanically

An instrument that reads, for every scored program, whether it has an improvement phase after its construction, of which kind, and whether that phase did anything on the hidden instances (`evotaste/open_tasks/phases.py`; notes in `docs/dev/OPEN_TASKS_NOTES.md`). It measures by running: the program runs unchanged in the sandbox while the answer it would return after its construction is recorded and compared with its final answer; where the two cannot be separated that way, the phase's statements are removed and the remainder is run as the construction alone. Against the readers' notes on 220 program sides it agrees on 92%, and it reads no program the readers saw as inert or without a phase as working. About 1.6% of valid attempts come out unknown.

On the census:

| | 4B | 27B |
|---|---|---|
| Valid attempts with an improvement phase | 19% | 53% |
| Of those, the phase improves the answer | 74% | 66% |
| Of those, the phase does nothing | 5% | 27% |
| Score of the construction alone, then with a working phase | 0.26 → 0.57 | 0.50 → 0.74 |
| Within a problem: working phase against the model's mean | +0.09 | +0.03 |
| Within a problem: inert phase against the model's mean | −0.01 | 0.00 |

The 4B rarely writes an improvement phase outside two families; the 27B writes one in half of its programs and a quarter of them do nothing, typically a local search placed after a construction that leaves it no move. Where a phase works it is worth a quarter to a third of the score scale. So whether a member improves its answers, and whether its improvement works, is a measurable dimension of method that varies within and between models and is paid by the reward.

## Open tasks in the engine

The engine now has an open-task kind (`docs/dev/OPEN_TASKS_SPEC.md`, WP-O2): a graded reward (the mean instance score, zero for every failure), a generated training stream over five training families (bin packing, makespan, p-median, set cover, Steiner tree; settings drawn from ranges and never equal to a probe setting), three selection families (black-box minimisation, knapsack, maximum cut) and the census's 64 problems as the probe and evaluation set. The four held-back families stay refused. Scoring a step of 128 attempts takes about 17 seconds on one worker and 16 to 24 with four workers at once. The centred advantage keeps its scale: its mean weight per attempt is the same as on single-answer problems (0.35), but only 4% of problems give no signal, against nearly half there.

## Pilot G: results

All eight clones reached step 24 at 08:15 (phase 2 at learning rate 1e-4 for both arms). Evaluation tag `g24`: the base model and the eight clones on 941 selection items (one per procedural family, 40 per real-data source; 569 logic, 252 math, 120 code), one sample; shards on four cards, 08:16 to 09:20. Deviation on 120 items at step 24.

Against the base model (accuracy in points; interval over items):

| Member | Accuracy | Difference to base | Mean answer, tokens | Cut off |
|---|---|---|---|---|
| Base model | 81.7 | | 1,204 | 9.7% |
| g1-pln / g1-own | 81.2 / 80.8 | −0.5 / −1.0 | 1,068 / 852 | 2.8% / 0.4% |
| g2-pln / g2-own | 83.4 / 82.4 | +1.7 / +0.6 | 718 / 456 | 0.2% / 0.6% |
| g3-pln / g3-own | 76.0 / 75.1 | −5.7 / −6.6 | 401 / 330 | 0.0% / 0.2% |
| g4-pln / g4-own | 82.7 / 79.5 | +1.0 / −2.2 | 460 / 550 | 2.1% / 1.2% |
| Plain arm, mean | | −0.9 (−2.5 to +0.8) | | |
| Own-direction arm, mean | | −2.3 (−4.1 to −0.5) | | |

By domain, base → plain arm → own arm: math 72.2 → 75.4 → 71.8; code 73.3 → 77.9 → 76.9; logic 87.7 → 83.8 → 83.3.

Own-direction against plain, same parent (`results/pilot-g/paired/report.txt`, 920 items every member answered; interval over parents and items):

| Measure | Difference | Interval | Parents agreeing |
|---|---|---|---|
| Accuracy | −1.2 | −2.9 to +0.8 | 3 of 4 |
| Held-out items of training sources | −2.6 | −5.8 to +0.4 | 4 of 4 |
| Unseen sources | −0.6 | −2.9 to +1.9 | 3 of 4 |
| Math | −3.5 | −8.5 to +1.1 | 3 of 4 |
| Answer length, tokens | −114 | −246 to +47 | 3 of 4 |
| Deviation from base, nats per token | +0.061 | +0.022 to +0.104 | 4 of 4 |

Reading:

- Twenty-four steps of training gave the 27B no accuracy on unseen-source items: the plain arm is 0.9 points below the base model, within noise. What training changed is length: answers are two to three times shorter and almost none is cut off. In math and code, where the base model lost answers to the token limit, the plain arm gained 3 and 5 points; in logic, where it did not, the arm lost 4. One lineage (g3) shortened its answers to a third and lost 6 points in both arms.
- The reward that favours a member's own direction did on the 27B what it did on the 1.7B, on a smaller scale over a shorter and gentler run: deviation up in all four lineages (by 0.06 nats per token, about a third), accuracy down by about a point (3 of 4 lineages, 4 of 4 on held-out items of the training sources). With four lineages this cannot reach conventional significance; the direction is the same as before and nothing suggests that a lineage's own direction pays on the larger model.
- The method comparison of members is still being judged.

## Pilot H started

Open tasks, 4B, eight unseeded lineages `h1`–`h8` under the centred rule, 32 problems × 4 attempts, 40 steps, learning rate 5e-5, probes every 10 steps, step 20 clonable (`configs/run/pilot-h.yaml`). The smoke run at 2e-4 moved each member 0.014 nats per token in one update and flipped its style, one member dropping its prose and the other tripling its cut-off share, so the rate was cut fourfold. Two workers started on GPUs 1 and 5 at 10:03; the other two start on GPUs 2 and 7 when pilot G's method judge ends. A step of a two-member worker takes 11 to 12 minutes, so 40 steps take about eight hours.

## Pilot G: method comparison of members

5,100 judged pairs on the evaluation items (`results/pilot-g/method-eval/analysis/report.txt`); the judge is the method census's, generous by the readers' count. Pairs in which both solutions derive their answer:

| Pair | Judged a different method |
|---|---|
| The base model's two answers to an item (floor) | 2.0% |
| A trained member against the base model | 3.0% (own arm 3.1%, plain arm 2.9%) |
| The two arms of one lineage | 4.0% |
| Two lineages in the same arm | 5.9% |

No difference from the floor is distinguishable from zero (member against base: +1.5 points, interval −0.9 to +4.1), and the own-direction arm does not differ from the plain one (+1.5, −0.3 to +3.6). Counting all pairs, the own arm reads 8.8% against 4.3%: the surplus is answers that state a result without deriving it, which the judge flags in twice as many of the own arm's pairs (3.9% against 1.7%). This repeats what a reader found on the 1.7B: the own-direction reward changes manner and thins the working, and leaves the method where it was.

The larger-model stage on single-answer problems is complete. Its findings are in `docs/findings/scale.md`.

## Audit of the open-task scorers

An independent audit (`docs/dev/audits/OPEN_TASKS_AUDIT_2026-11-29.md`) attacked the scorers with programs written to be paid without doing the work. Sound under attack: validity checks (the host re-checks every answer on its own copy of the instance), processor-time accounting including child processes, the result channel, the score anchors on all 1,344 problems it generated, and the separation of training, selection and held-back families. Three defects:

1. **Libraries outside the statement could be imported and were paid.** The statement allows the standard library, NumPy and SciPy; the sandbox exposed the whole environment. A seven-line call of a graph library's Steiner routine scored 0.69 to 0.79 where the 4B averages 0.17 to 0.20, and five of pilot H's first 1,024 attempts already imported such libraries. Closed the same morning (`e402d77`): any import outside the three fails as an ordinary import error, so the attempt scores zero. All 64 census problems and reference scores are unchanged, and of 840 scored census attempts only one known non-deterministic program changes its record. Pilot H's workers were moved onto the fixed scorer at their next checkpoint after 10:53, with members at steps 2 to 5; attempts scored before that keep their rewards.
2. **The kernel key store is a channel between sandboxes.** A program using raw system calls can leave data that another sandbox reads; a non-deterministic program can cache its answer there to pass the repeat check. No program written by a model does anything of the kind. A filter on the key system calls is being added; it also covers the Round 2 code verifier, which shares the sandbox.
3. **Malformed output crashed the scorer instead of scoring zero** (an integer too large to convert, a forged or deeply nested result). Fixed with the first.

Recorded limitations confirmed and measured: the clock is less blocked than the notes said (timers and several clock functions still work), which the statement's wording overstates; a program can read the black-box function's hidden parameters by introspection and can reset its evaluation counter, which matters for evaluation only, since that family is not trained on; 22 of 3,348 runs in pilot H so far used more than two thirds of the time limit, where a loaded machine could turn them late.

## Pilot H at half-time

Scorer versions during the run: prepared under harness `b7001ce8…`; from each worker's first checkpoint after 10:53 (members at steps 5 to 6 for h1–h4, 2 to 3 for h5–h8) under `2566399…` (imports limited to the statement's libraries); later restarts use `f820bc24…` (key system calls refused, wider clock guard), which changes no reward of any program seen.

First look at 14:16 with the run report (`python -m evotaste.analysis.open_run runs/pilot-h`; probes are one sample on 40 training-family and 24 selection-family problems, about ±0.035 and ±0.045):

| | Base model | Step 10 (8 lineages) | Step 20 (6 lineages) | Step 30 (2 lineages) |
|---|---|---|---|---|
| Score, training families | 0.438 | 0.546 | 0.583 | 0.647, 0.575 |
| Valid programs, training families | 75% | 86% | 95% | 95%, 95% |
| Score, selection families | 0.429 | 0.404 | 0.353 | 0.404, 0.321 |
| Valid programs, selection families | 92% | 87% | 81% | 83%, 71% |

- Training works and is fast: +0.11 on the training families after 10 steps and +0.15 after 20, on settings never trained on. Most of it is validity; the score of valid programs moves from 0.58 to about 0.61.
- It does not carry over to the three families never trained on: their score is flat at step 10 and lower at step 20 in all six lineages measured (mean −0.08), with fewer valid programs.
- No lineage has adopted an improvement phase on the training families (0 to 8% of valid programs at step 20; one lineage showed 23% at step 10 and 8% at step 20).
- Deviation from the base model grows steadily at the learning rate of 5e-5, to 0.04 to 0.10 at step 19. Half of the lineages write longer answers than the others (200 to 280 thousand tokens per step against 80 to 200) and train more slowly.

No clones were added at step 20: the lineages do not yet differ in anything a clone could inherit. The run continues to step 40, followed by an evaluation with eight samples per problem.
