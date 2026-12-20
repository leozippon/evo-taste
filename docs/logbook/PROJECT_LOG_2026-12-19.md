# Project log, 19 December 2026

## State on return

`long-1` ended on 9 December at 20:17 with all seventeen adapters at step 300 and no member failed. The unattended chain then evaluated the last adapters (tag `final`) and those kept at step 25 (tag `early`), wrote the run report and the harvest ranking, and stopped on 10 December at 01:37 with `docs/harvest/long-1.yaml` uncommitted and no blind family opened. Nothing ran between then and today. GPUs 0 to 3 were free.

## Harvest and blind opening

1. `harvest rank` was run again and gave the same manifest byte for byte. It names m16 as harvested, then m10 and m12, and m02 as the early harvest.
2. The manifest was committed alone and pushed (`5321be6`).
3. `harvest blind` ran once, as one shard on GPU 0, from 01:12 to 02:39 host time: the base model, seventeen adapters at step 300 and m02 at step 25, eight samples on 48 problems, 7,296 attempts. The guard accepted the manifest and wrote one ledger row. The ledger row and a note in `blind-exposures.md` were committed and pushed (`71bbc65`).
4. The judge compared 3,745 pairs on GPU 3 in parallel (`configs/comparison/long-1.yaml`). The project used two cards at most.

## A defect in the method readings

`harvest method` stopped on its first travelling-salesman program. That family's canonical form of an answer took the minimum of the tour and raised on the empty tour, which a program holds before it has placed a city. The instrument's own guard catches type errors from answers of the wrong form, not this one. The function now returns an empty tour as it is, with a test over every family's canonical form (`3348499`). No score depends on canonical forms and no reading of that family existed before, so nothing measured earlier changed. The readings were started again and completed.

## Reader check of the judge

Six reader sub-agents labelled the judge's sample of 120 pairs, two readers per third, without access to the judge's verdicts. The two readings agree on 118 of 120 relations and on all 240 labels of whether a program has an improvement phase. Their notes are worded differently, but both are the same reader model, so this counts as one independent check. Against the judge: 88% agreement, kappa 0.82. Where the judge says different, 75 of the readers' 82 labels agree. The judge's "variant" is read as "same" in 14 of 62 labels.

## Results

They are in [findings/long-horizon-run.md](../findings/long-horizon-run.md). In brief:

- H1, gradual divergence: supported. The lineages' share of the variation in method grows from zero to 0.20 on training families and 0.38 on selection families.
- H2, spread and failure: supported. Selection scores span 0.18 to 0.38 around the base model's 0.23, and twelve members lose most of the black-box family.
- H3, harvest: supported with a modest effect. m16 minus the base model is +0.056 on the blind families, minus the median member +0.070, and the rank correlation of selection and blind scores is 0.55.
- H4, coherence: a member's method on training families predicts its method on unseen families (0.86 and 0.70), but adds nothing to its training score in explaining its blind score.
- H5, horizon: supported. The late harvest is 0.080 above the early one.
- The wide baseline matches the harvest (−0.002) and beats the best of four random members by 0.038.

## The phase instrument against the readers

The readers' labels of whether a program has an improvement phase were set against the instrument's readings of the same 240 program sides. They agree on 220 (92%), on families written in November and in December alike. The instrument's known blind spot shows on max-cut, where a search from an all-zero start counts as construction. The full comparison report is under `results/long-1/comparison/report/`. Its mechanical lineage figures from the eight-sample evaluations match the probes: 0.04 and 0.10 at step 25, 0.21 and 0.37 at step 300, on training and selection families.

## Follow-ups asked for by the owner

The owner asked for three things before any new long run: a diagnosis of m14 against m16 and the wide baseline, replications of the wide baseline, and a proposal for the next iteration.

- `configs/run/wide-replicas.yaml` repeats the wide baseline's course on the long run's stream and fixed problems under three other seeds, two at 5e-5 and one at 2.5e-5, as baselines only. It is being prepared and will train on GPUs 0, 1 and 3, one member per card. `scripts/roll_run.sh` replaces the ad-hoc helper that restarted the long run's workers every 40 steps.
- The harvest code refuses a run without ranked members. A developer sub-agent is extending `rank`, `blind` and `report` so that such a run goes through the same guard and ledger, and can be reported beside a reference run.
- An auditor sub-agent is reading the programs of m14, m16 and the wide baseline and splitting their gaps into validity and quality.
- To ground the proposal, a second developer is building a census of multi-turn refinement without training: the untrained 4B and 27B models get four turns per problem with sandbox feedback on practice instances. `configs/run/base-27b.yaml` prepares the 27B model on the same fixed problems.
- After the fact, on the long run's data: ranking members by their mean rank over the five usable selection families would have picked m10 (0.365 on blind, second of sixteen) and correlates with blind scores at 0.62, against 0.55 for the registered mean. m16 stays first when any one selection family but the black box is left out.

## The m14 diagnosis

The auditor's notes are in `results/long-1/diagnosis/m14-m16-wide.md` and their substance is in the findings page. m14's blind lead over the wide baseline is 75% the travelling-salesman family, where it writes one bug-free nearest-neighbour program, and its valid programs there are no better than the base model's. The black-box collapse is a missing `from typing import Callable`, checked over all members: nine crash on it in two thirds or more of their programs.

Three figures from the same data, computed for the proposal:

- On the training families the valid share went from 0.64 for the base model to 0.90 for the members, and the quality of valid programs from 0.48 to 0.54. About three quarters of the gain is validity.
- On the ten unseen families that are not dead, a member's score varies between families 4.3 times more than members differ (variance 0.0135 against 0.0031). The mean over 6 families then has a reliability of 0.58, over 12 of 0.74 and over 20 of 0.82. Ranks within families give 0.62, 0.77 and 0.84.
- The variance of the members' means with quality fixed at the family mean is 0.0016 and with validity fixed 0.0017, of 0.0045 in all.

## Replications of the wide baseline

The three workers of `wide-replicas` started at 05:23 host time on GPUs 0, 1 and 3, under the supervisor with a restart every 40 steps and the chain that evaluates and ranks after the last step. The run's fixed problems and stream are byte for byte those of `long-1`. A step takes four to five minutes.

The harvest code now takes a run of baselines only (`24d3dc1`): `rank` writes a manifest with nobody harvested, `blind` goes through the same guard and ledger, and `report --reference` sets every adapter against another run's base model, harvested member, baselines and best of four on the same blind problems. Rebuilding the long run's manifest with the new code reproduces the committed file.

Training ended at 20:15 host time. The replicas wrote ever shorter programs, so steps sped up from five minutes to under two. The chain evaluated the last adapters eight times on the fixed problems and wrote the manifest, which was rebuilt on a clean tree, committed alone (`9149c88`) and pushed before the blind evaluation. The blind evaluation ran under a second ledger row at 20:54.

| Wide member | Learning rate | Selection families | Blind families |
|---|---|---|---|
| In the long run | 5e-5 | 0.294 | 0.359 |
| Seed 1018 | 5e-5 | 0.313 | 0.213 |
| Seed 1019 | 5e-5 | 0.303 | 0.314 |
| Seed 1020 | 2.5e-5 | 0.330 | 0.315 |

The base model scored 0.301 in this evaluation and 0.302 in the long run's. So the long run's wide member was a lucky draw: four seeds average 0.300, the untrained model's score, and the harvested member (0.358) beats each replica. Two families decide a wide member's score. Seeds 1018 and 1019 lost closest string (0.15 and 0.27 against the base model's 0.60), and seeds 1018 and 1020 never learned valid tours for the travelling salesman (0.09 and 0.05 against 0.31 to 0.32 for the other two). The findings page and the summary no longer say that one wide model does as well.

## Refinement census

`evotaste/refine.py` measures, without training, whether a model improves its program from what the sandbox says: four turns per episode, feedback from two practice instances after each turn, and the episode returns the turn with the best practice score. Its report sets the returned program against the best of as many independent first attempts chosen by the same rule, because a gain over the first turn can be nothing but choosing among more attempts.

On 72 probe problems with 8 episodes each, hidden reward:

| Model | First turn | Returned after 4 turns | Best of 4 first attempts | Feedback adds |
|---|---|---|---|---|
| 4B, untrained | 0.292 | 0.448 | 0.449 | −0.001 (−0.016 to 0.013) |
| 27B, untrained | 0.284 | 0.632 | 0.547 | +0.085 (0.059 to 0.112) |

- The valid share of the returned program is 0.87 for the 4B and 0.90 for the 27B, from 0.64 and 0.46 at the first turn. Four attempts with a practice check give the untrained 4B the valid share that 300 steps of training gave the members.
- After a valid program the 4B's next program is better about as often as worse. The 27B's is worse more often than better, and a quarter to a third of them no longer run. Neither model improves a working program from the feedback as it is worded now.
- The 27B's first turn in the census (0.284) was below its probe (0.358 on one sample per problem). An evaluation with 8 samples per problem gives 0.288, so the census is right and the probe was a lucky draw. A third of the 27B's first answers are cut off at the token limit (32%), which is why its single attempts score no higher than the 4B's (0.292) although its valid programs are much better.

An auditor read the trajectories of both censuses (`results/long-1/refine/reading-base-t4.md` on the compute side) and found no flaw in the measurement. Practice and hidden scores correlate at 0.98.

- The models misread the score. The 4B calls 0.30 excellent, and the 27B reads 0.82 as 82% of the optimum when the program is within 3% of it.
- Nothing tells them time is left. Valid programs use 0.09 to 0.18 s of the 2 s limit, and only 2% (4B) and 11% (27B) of the next programs add search time.
- The 4B mostly repeats itself. After a valid program its next one has exactly the same hidden reward 46% of the time (27B 23%), and consecutive programs are 0.71 similar at the median (27B 0.36).
- The 27B gains by adding a search and loses by retyping. It adds 14 lines per turn and rewrites the whole program, and 29% of its valid programs are followed by one that fails (113 crashes, 76 cut off, 69 late). None of the 32 programs that kept 90% of the previous code broke.
- A crash message without a line is hard to use. An index error is repaired 14% (4B) and 39% (27B) of the time, a name error, whose message names the variable, 43% and 73%.

The feedback was rewritten on these findings. Each message now says what 0.3 and 1 stand for, gives the program's objective value beside the trivial and the reference value, gives the CPU time used against the limit, names the best program so far and says it is the one that counts. Syntax errors quote the offending line. Runtime crashes still carry no line, because the harness keeps no traceback. That change waits until the replications have finished, so that their training code stays what the long run's was.

The censuses of trained adapters under the first wording were cancelled before they started. The second wording is the one a run would use, so it is the one worth measuring them under. Five censuses with it ran on one card: the untrained 4B, then the wide baseline, m16 and m14 at step 300, then the untrained 27B.

`scripts/hand_over.sh` was removed with its tests: the long run never used it, and its test failed two times in three on a clean tree.

## Censuses under the informed feedback

All 72 probe problems, 8 episodes, 4 turns, hidden reward. "Repairs" is the share of programs that run after a first program that did not.

| Model | First turn | Valid at first turn | Returned after 4 turns | Best of 4 first attempts | Feedback adds | Repairs |
|---|---|---|---|---|---|---|
| 4B, untrained | 0.302 | 0.64 | 0.436 | 0.461 | −0.025 (−0.042 to −0.010) | 0.45 |
| wide at step 300 | 0.486 | 0.85 | 0.533 | 0.537 | −0.004 (−0.018 to 0.010) | 0.26 |
| m16 at step 300 | 0.476 | 0.87 | 0.509 | 0.517 | −0.008 (−0.019 to 0.003) | 0.16 |
| m14 at step 300 | 0.421 | 0.84 | 0.457 | 0.456 | +0.001 (−0.011 to 0.013) | 0.23 |
| 27B, untrained | 0.290 | 0.47 | 0.632 | 0.576 | +0.057 (0.038 to 0.074) | 0.57 |

- The better wording changed nothing for the 4B. Its returned score is 0.436 against 0.448 under the first wording, and feedback still adds nothing over drawing again.
- The 27B uses feedback under either wording. Its returned score is 0.632 both times. Under the informed wording its lead over as many independent attempts is 0.06 to 0.07 from the second turn on, and under the first wording it was 0.085 after four turns.
- Training on single attempts did not teach the members to use feedback, and it cost them the ability to repair. After a first program that does not run, the untrained 4B's next one runs 45% of the time and a trained member's 16 to 26%.
- Training concentrated the members. The best of four first attempts is 0.04 to 0.05 above one attempt for a trained member and 0.16 above for the untrained model.
- On the selection families, which no member trained on, the untrained 4B's best of four first attempts scores 0.435. The trained members' single attempts score 0.28 to 0.36 there and their best of four 0.36 to 0.46. Most of what 300 steps bought on unseen families can be had from the untrained model by drawing four times and checking on two practice instances.

## Seeded start and the system sentence

`refine run --seeded` starts an episode from the family's trivial valid program, shown in the first message with its feedback. The episode can then never return less than 0.3, and a failed attempt costs a turn and nothing else.

| Untrained model, start, system sentence | Cut off at first turn | Tokens at first turn | Returned after 1, 2, 3, 4 turns | Feedback adds |
|---|---|---|---|---|
| 4B, seeded, "Reason step by step" | 26% | 2,248 | 0.411, 0.456, 0.478, 0.489 | −0.009 (−0.023 to 0.007) |
| 4B, seeded, brief answers | 0% | 516 | 0.394, 0.434, 0.452, 0.462 | −0.026 (−0.038 to −0.013) |
| 9B, unseeded, "Reason step by step" | 95% | 3,984 | 0.034, 0.234, 0.340, 0.423 | not readable |
| 9B, seeded, "Reason step by step" | 94% | 4,009 | 0.318, 0.420, 0.484, 0.525 | not readable |

- A seeded episode returns a valid program 99.7% of the time. Validity is out of the episode's score.
- The system sentence is a relic of the single-answer rounds, and it is what cuts answers off. Under "Reason step by step, then give your final answer" the 9B (`/Data/public/Qwen3.5-9B`, tried as a model between the two) writes prose until the token limit in 95% of first answers, and the 27B in 32%. The 9B's censuses under that sentence measure the cut-offs and not the model, so its "feedback adds" cannot be read.
- `refine run --system S` replaces the sentence. The brief sentence is "Say in at most three sentences what you will do and why, then give the complete program in one fenced Python code block. Write nothing after the block."
- With the brief sentence the 4B's answers are a third as long and none is cut off. Its valid programs are slightly weaker (returned 0.462 against 0.489), and the pilot took 30 minutes on one card against 92.
- No 4B uses feedback. The untrained model does not under either wording, either start or either system sentence, and the trained members do not.

The 9B profile is not in the repository. Its patch and run config are kept on the compute side under `logs/long-1/` until the model is chosen or dropped.

## Housekeeping

- `docs/summary.md` reports the run and its status.
- The long-run section of `docs/dev/ENGINE_NOTES.md` now records how the run was run, in place of instructions for a run in progress.
