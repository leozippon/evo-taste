# Project log, 5 December 2026

## Pilot H: final results (from the evening of 29 November)

Pilot H finished on 29 November at 17:07 (eight unseeded 4B lineages, plain training, 32 problems × 4 attempts, 40 steps, learning rate 5e-5, five training families and three selection families). Evaluation tags `e20` and `e40`: the eight lineages at steps 20 and 40 and the base model, eight samples on each of the 64 fixed problems. Method comparison: 1,440 judged pairs, the mechanical reading on about 7,400 valid attempts (`results/pilot-h/open-method-eval/analysis/report.txt`).

| | Base model | Step 20 | Step 40 |
|---|---|---|---|
| Score, training families | 0.398 | 0.559 to 0.595 | 0.584 to 0.644 |
| Valid programs, training families | 68% | 87 to 98% | 91 to 99% |
| Score of valid programs, training families | 0.579 | 0.601 to 0.653 | 0.602 to 0.658 |
| Best of eight, training families | 0.651 | 0.616 to 0.679 | 0.609 to 0.675 |
| Score, selection families | 0.359 | 0.300 to 0.413 | 0.292 to 0.378 |
| Valid programs, selection families | 80% | 71 to 81% | 72 to 86% |

- Against the base model, paired by problem: training families +0.19 to +0.25 at step 40; selection families −0.07 to +0.02, with one lineage (h8) clearly below (−0.067, interval −0.109 to −0.028).
- Best of eight on training families did not rise: +0.02 for three lineages, −0.04 for five.
- Method by the judge, variant or different: two attempts of one member on training families 21.9% at step 20 and 9.4% at step 40, against 50.0% for the base model; two lineages 23.3% and 25.0%. On selection families the members stay near the base model (64% and 62% against 50%, within noise).
- Improvement phases, mechanically read: on training families the base model has one in 5.9% of valid programs; at step 40, h3 14.9% (95.7% working), h1 3.4%, h2 3.2% (none working), h7 3.0%, h4 1.0%, h5, h6 and h8 none. On selection families the base model has one in 39.6%; the lineages range from 10.9% (h8) to 50.7% (h2).
- Share of the variation between lineages (intraclass correlation after removing problem effects; p against labels shuffled within problems): "has a working phase" on training families 0.026 at step 20 and 0.097 at step 40; "has a phase" 0.051 and 0.083; on selection families 0.014 and 0.026, 0.035 and 0.059; all p ≤ 0.004.
- Answers per attempt shrank from about 1,400 tokens to 200 to 835. Deviation from the base model at the last update: 0.10 to 0.27 nats per token.
- Imports of libraries outside the statement: none at step 40.

Reading: in forty steps every lineage learned to write valid programs for the families it trains on, and nothing else shows in the scores; nothing carries to unseen families; on the trained families each lineage settles on one construction per family. Under that, the lineages have begun to differ in whether they improve their answers, and the difference is growing. The pilot is written up in `docs/findings/open-task-pilots.md`.

Pilot I (the same on the 27B) never started: the evening chain looked for its prepared run directory minutes before the directory was rebuilt, logged "not prepared" and went on. It was not rerun, because of the direction below.

## Direction from the owner

On 5 December the owner gave three instructions. Stay with the idea that matters most, which may differ from the present setup: a model develops its own biases gradually over long-horizon trajectories, models are allowed to degrade or fail, and the best performers are picked out; the evaluation environment may have to change for that. Fix what is broken in the simplest way and refactor instead of stacking patches. Review the whole repository so that the code is clean, clearly structured and elegant, without redundancy, unused caches or historical debt, keeping only the latest and simplest version.

How this was read. The long horizon is the length of a member's own life of training: hundreds of steps on its own attempts with nothing pulling it back. Rounds 1 and 2 and the pilots ran 12 to 120 steps and spent most of their effort on comparing rules and on instruments. The next experiment is therefore the thing itself: one long run of a population, tolerant of failure, with a harvest and a blind test. Open tasks are its environment, because they are the only tasks tried on which a lineage has a method to make its own and a reward that pays for it, and because their problems do not run out and their reward does not saturate.

## Decisions

- **The long-horizon run** is fixed in `docs/design/protocol.md`, rewritten today: members start from the bare 4B model and differ only by seed; 300 steps of 24 problems × 4 attempts; two learning-rate strata; probes and kept adapters every 25 steps; no rescue or replacement, a failed member stops and stays in the population; harvest on selection families; the blind families opened once after the manifest is committed; an early harvest at step 25 and a wide member as comparisons.
- **The environment grows from 8 to 24 families**: 12 training, 6 selection, 6 blind. The roles of twelve new families were drawn by seed and committed (`configs/open-tasks-roles-2.yaml`) before any of their code existed; with the four families held back since 29 November that makes six blind families. Two developers are writing the sixteen missing families; blind families are exercised with their own reference programs only.
- **The repository is reduced to what this run needs.** The state before the clean-up is tagged `before-cleanup-2026-12-05`. A developer is removing the single-answer environment, seeding, every amplification rule but the plain update, the method census and their analyses, and is unifying what was duplicated; the 4B and 27B model paths stay.
- **Documents.** The summary, the protocol and the environment design describe the current design only. The design documents of Round 2 and of the larger-model stage were removed; their results stay in `docs/findings/`.
- **The second blind vault of single-answer items is retired unopened.** Its definition leaves the repository with the single-answer environment and remains under the tag.

## Housekeeping

- Disk: scratch and smoke runs, scratch logs and caches removed from the project directory on the compute host, 57 GB. The finished experiments' run directories were kept (about 250 GB, mostly adapter checkpoints of runs the current code no longer reads).
- Models: during the week the base models moved to the machine's shared model directory (`/Data/public`); the model profiles are being pointed there. The project's copies in the shared Hugging Face cache are gone; that cache belongs to several projects and was not touched.
- GPUs: another user's jobs hold GPUs 4 to 7. Of GPUs 0 to 3, agreed with the owner's other sessions: socio-evo has 0 and 1 from about 20:00 today until about the morning of 7 December; GPU 2 is a shared window card for socio-evo's short fits and auto-trade's daily window; this project has GPU 3 continuously and adds 0 and 1 when they are released.

## The repository after the clean-up

Done by one developer in three parts between 11:20 and 21:20, on top of the tag `before-cleanup-2026-12-05`.

| Area | Lines before | Lines after |
|---|---|---|
| Python package, before the new families | 23,057 | 7,632 |
| Tests | 8,461 | 3,702 |
| Scripts | 1,309 | 222 |
| Configuration | 5,439 | 173 |
| Developer notes | 2,986 | 614 |

- **Removed**: the single-answer environment (dataset ingestion, suites, vault, strata, census, the answer verifiers), seeding, every update rule but the plain centred one, culling with replacement, clones and run forks, the method census with its rescues and approaches, the open-task census as a separate pipeline, all analyses that read these, old pilot configurations, the 1.7B profile, thirty unused dependencies.
- **Kept and unified**: one way to get a model's attempts on fixed problems (evaluation, with the base model as the adapter-free member), one pairs, judge and report path, one sandbox pool, one builder for fixed problems and the training stream. The instruments that read method live apart from the families and scoring. Roles of families come from the three committed draw files, each verified against its draw.
- **A run's code version** is one hand-bumped scoring number stamped into runs and evaluations; nothing pins source hashes any more.
- **Layout**: `evotaste/` (config, worker, member, trainer, 8-bit loader, sampler, evaluate, stages, harvest), `evotaste/sandbox/`, `evotaste/open_tasks/` (families, harness, problems, self-test), `evotaste/method/` (phases, comparison, judge, reports).
- **Found broken on the way and fixed at the root**: tests stalling under load (thread cap), a reference "invalid" program that was sometimes valid, a supervisor that did nothing without a card list, compressed files differing by timestamp, a self-test that never checked a run's own problems.

New for the long run: the failure rule; adapters kept at every probe step; member roles (a baseline is never ranked) and per-member attempts; the harvest (ranking, manifest, the guarded blind evaluation with its ledger, the report with the protocol's comparisons and H4); the lineages' share of variation over time in the run report; a static flag for introspection in scored programs; the training stream built in blocks; a supervisor that stops restarting a list after three restarts without progress and hands regrouped members over at a checkpoint.

End-to-end check on the 4B (GPUs 1 to 3, afternoon): a hard kill and resume, supervisor restarts, a killed evaluation shard resumed, harvest ranking with a baseline left unranked, a member destroyed by an absurd learning rate failing by the probe rule while its neighbour finished, the method comparison with the 27B judge, and the blind guard refusing an uncommitted and a missing manifest on the real repository. Consistency limits of the 4B re-measured on nine adapters up to a deviation of 1.34 nats per token: a correctly served adapter's gap does not grow with deviation on this model; the limits were given a small part per deviation anyway, since a swapped adapter's gap is the deviation itself.

The suite has 375 tests and passes in the synchronised environment.

## Twenty-four families

Sixteen families were written by two developers in new files while the clean-up ran, each with a strict validity check attacked by its author, four reference programs, eight fixed settings and ranges for the training stream: bandwidth, flow shop, generalised assignment, graph partition, facility location, job shop, graph colouring, travelling salesman; independent set, maximum satisfiability, quadratic assignment, linear ordering, vehicle routing, strip packing, closest string, weighted tardiness.

An independent audit (`docs/dev/audits/OPEN_TASKS_AUDIT_2026-12-05.md`) confirmed validity, objectives, generators and reproducibility for all sixteen: no invalid answer scored, no valid answer was rejected among 48,000 fuzzed answers, every objective matched an independent implementation, no instance leaks its optimum. It found one defect and two inexact statements, all fixed before integration:

- **Job shop's scale.** Its trivial anchor (jobs one after another) was so weak that a schedule making no decision earned 0.66 on average and once 1.0. The anchor is now that no-decision schedule; the standard and strong programs were strengthened and the settings re-chosen; the control now scores 0.30.
- **Two blind families described their instances inexactly** (a customer count off by one, a due-date window rounded); both statements are now exact, with tests.

Accepted limitations: in several families a one-line structural rule reaches the lower standard band (0.60 to 0.66); colouring and bandwidth have coarse integer scales; vehicle routing's top is compressed; where the reference is a heuristic's longer run, a better program scores 1 and no more.

Self-test of all 24 with reference programs only, fresh seed, 612 problems: every reference program valid and reproducible, every invalid one invalid, scores in order everywhere; 11 problems with one score outside its band by a few hundredths. On the long run's own 3,744 problems: no validity failure, 131 problems (3.5%) with a score outside its band by at most 0.08, most of them the standard program above 0.8 on makespan and bin packing.

## The long-horizon run started

`long-1` (`configs/run/long-1.yaml`, revision `4bdddae`, scoring version 4) started at 21:33 on GPU 3 under the supervisor, all 17 adapters in one worker.

- 16 members `m01` to `m16`, seeds 1001 to 1016, odd-numbered at learning rate 5e-5 and even-numbered at 2.5e-5; baseline `wide` at 5e-5 with 16 attempts per problem.
- 300 steps of 12 problems, one of each training family, 4 attempts each; probes and kept adapters every 25 steps on 72 of the 144 fixed problems.
- Base model's probe: 0.289 on training families and 0.268 on selection families; the failure floor is 0.144.

The numbers were cut before the first training step after a trial showed the first configuration (24 problems a step, probes on all fixed problems) would take nine to ten days: 114 minutes a step with all adapters on one card at the base model's answer length of 1,610 tokens. As started, a step is expected to take about an hour on one card and 20 minutes on three, about five days in all, and less if answers shorten as they did in pilot H.

Known at the start: the base model produces no valid program for generalised assignment and few for job shop; the mechanical reading of improvement phases has not been checked against readers on the new families and reads two reference constructions (facility location's greedy opening, maximum satisfiability's Johnson rule) as working phases.

An independent pre-flight review of the engine was commissioned at 16:05 and had not reported when the run started; its findings will be applied at a checkpoint or by a restart.
