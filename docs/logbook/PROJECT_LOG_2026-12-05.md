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
