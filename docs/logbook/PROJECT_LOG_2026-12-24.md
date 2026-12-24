# Project log, 24 December 2026

## p1 at step 30: the 27B at 1e-4 fails by length too

p1's records came back in a copy session at 02:13 UTC, and its run report is `results/refine-pilot/run-report/report.txt`.

| probe | training | selection | first answers cut off | later answers cut off | returns the given program |
|---|---|---|---|---|---|
| step 0 | 0.715 | 0.664 | 30% | 4 to 9% | 12% |
| step 15 | 0.691 | 0.705 | 51% | 27 to 40% | 16% |
| step 30 | 0.616 | 0.593 | 47% | 28 to 41% | 22% |

- The loss on the training families at step 30 is 0.099 (standard error 0.029, paired over 48 problems).
- In training its first answers shortened to about 2,500 tokens over the first ten steps and then grew. Over its last four steps 62 to 75% of its first answers and 46 to 75% of its later answers were cut off at the limit, and its training reward was 0.46 to 0.60 against 0.68 to 0.73 early on.
- So every 27B member that was followed to a probe at 1e-4 or 2e-4 lost: p1 by 0.10 at step 30, p3 by 0.13 at step 15, p4 by 0.03 at step 15. None gained.

p1's step-30 adapter is kept on both sides and its resume checkpoint on Zenith is freed.

## The limit's sentence on the untrained 27B, with more probes

The second 27B pilot adds probes of the untrained model on both sides.
A member's probe at step 0 is the untrained model under another seed.

| | probes | training | selection | first answers cut off | crashes in answers two to four |
|---|---|---|---|---|---|
| without the sentence | 7 | 0.676 to 0.715 | 0.628 to 0.692 | 29 to 39% | 4 to 15% |
| with the sentence | 3 | 0.647 to 0.698 | 0.609 to 0.681 | 20 to 27% | 16 to 21% |

The two new probes without the sentence are the plain run's base probe (0.702, 0.679) and low4's at step 0 (0.696, 0.692).
The new probe with it is low3's at step 0 (0.698, 0.647).
The picture of 23 December holds: with the sentence fewer first answers are cut off and more later answers crash.
The cost in score is small, about 0.02, and low3's probe lies inside the range without the sentence.

## The low-rate 27B members' first steps

Both members train with the sentence and with the rate rising over ten steps.

- low1 (5e-5) is at step 11. Its training reward has no trend yet (0.60 to 0.73 from step to step). Its first answers run to 3,000 to 4,100 tokens with 12 to 38% cut off, against 2,500 and 4% in its first step.
- low3 (2.5e-5) is at step 8, with first answers of 2,800 to 3,700 tokens and 12 to 25% cut off.
- low4 (2.5e-5, without the sentence) is at step 1. low2 (5e-5, without) lost its first probe to a stop and starts it again.

The probes at step 15 are the first reading.

## Zenith: a copy session that cost no card, and stops without a session

- The CPU-only copy machine was not admitted. Eighteen admission checks over three hours all answered that the CPU queue had no capacity. A wait of 24 hours with a check every 15 minutes follows, and it creates the machine once when admitted.
- One session of the A100 machine ran from 02:13 to 02:34 UTC, at a moment when no job of ours was in a probe. No job of ours was stopped during it. Of three sessions watched, two came with a stop and one did not.
- The platform stops our jobs without any session as well: three between 00:14 and 01:08 UTC and two more at 02:11, in the same second. low2 lost its first probe twice.
- There is no time limit for low-priority jobs. Of 36 jobs stopped by the platform so far, eleven held a card for more than an hour, between 1.5 and 12.8 hours.
- Storage after the session: 9.84 GiB free. With four members holding checkpoints it settles at about 7.2 GiB and dips to about 4.6 GiB while a member commits.
- Card-hours: 26.36 of 168 used this week.

## Warmup test: warm4 at step 15

warm4 (1e-4 after a warmup of ten steps) scores 0.514 on the training and 0.477 on the selection families at step 15, against 0.501 and 0.487 at its start.
Its twin without warmup, p4, stood at 0.529 and 0.487 at step 15 and fell to 0.465 and 0.422 by step 30.
The probe at step 30 is the one that tells them apart.
