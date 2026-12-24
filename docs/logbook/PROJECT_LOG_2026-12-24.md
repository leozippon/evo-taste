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

## Horizon pilot at step 100: the gain has stopped growing

| member | rate | training at 0, 25, 50, 75, 100 | change at 100 (se) | selection at 0, 25, 50, 75, 100 |
|---|---|---|---|---|
| h1 | 5e-5 | 0.484, 0.504, 0.526, 0.549, 0.534 | +0.050 (0.023) | 0.488, 0.487, 0.512, 0.523, 0.494 |
| h2 | 2.5e-5 | 0.490, 0.519, 0.535, 0.528, 0.512 | +0.022 (0.018) | 0.481, 0.520, 0.499, 0.521, 0.518 |

This corrects the reading at step 75, where h1 looked as if it rose evenly from probe to probe.
Both members stand lower at step 100 than at step 75, by less than one standard error of a probe.
Taken together, a member gains about 0.04 on the training families in its first 50 steps and nothing that a probe can see after that.
The training reward over all 100 steps has a trend of +0.003 per ten steps for h1 (standard error 0.001) and +0.001 for h2, which is 0.03 and 0.01 in all and agrees in size with the probes.

Other readings at step 100.

- h1's first answers are cut off in 17% of probe episodes, against 5% at step 75 and 8% at its start. h2's are at 4%.
- The share of returned programs with an improvement phase fell in both: for h1 to 19% on training and 16% on selection families (from 25% and 26%), for h2 to 26% and 31% (from 34% and 43%).
- The lineages still differ in how they work: the share of revisions kept (lineage share 0.11 on training and 0.08 on selection families, p 0.001) and whether a program has a phase on selection families (0.10, p 0.004).
- Both return the given program in 21% of episodes.

What this means for the long run.
At the rates that do not run a member into the answer limit, a member's gain is about the size of two standard errors of one probe, and it is reached early.
A population of sixteen such members would differ from each other by less than that.
A harvest could then only be told from the median member with far more evaluation than a probe, and might not differ from it at all.
The check-in has to face this, and the remaining probes (steps 125 and 150, the warmup members at step 30, the low-rate 27B members at step 15) are read with it in mind.

## Warmup test, final: at 1e-4 with warmup the two lineages part

| member | training at 0, 15, 30 | change at 30 (se) | selection at 0, 15, 30 | returns the given program at 0, 15, 30 |
|---|---|---|---|---|
| warm3 | 0.500, 0.477, 0.478 | −0.022 (0.020) | 0.475, 0.499, 0.444 | 22%, 29%, 34% |
| warm4 | 0.501, 0.514, 0.536 | +0.035 (0.015) | 0.487, 0.477, 0.513 | 29%, 22%, 21% |

- warm4 gained in 30 steps what a member at 5e-5 gains in 50. Its first answers are cut off in 30% of probe episodes at step 30, against 8% at its start, so it is moving towards the limit while it gains.
- warm3 lost. Its later answers crash more often (15 to 16% at step 30 against 3 to 9% at its start) and it returns the given program more often.
- Their twins without warmup, p3 and p4, were both below their start by step 30.
- At step 30 the two warmup members lie 0.058 apart on the training and 0.069 on the selection families. The two members of the horizon pilot lay at most 0.033 apart on either, at any probe.

Reading.
The low rates and this rate are two different regimes.
At 5e-5 and below every member gains a little and the members stay together, which gives a harvest nothing to choose from.
At 1e-4 with warmup the lineages part within 30 steps, on training and selection families alike, and some lose.
That is the regime the project's idea describes, with the open question of how long a member that gains there lasts before its answers reach the limit.

## A pilot of that regime over 100 steps

`refine-lifetime-4b` follows three new lineages of the 4B at 1e-4 with warmup for 100 steps, with a probe every 25, on the same stream, fixed problems and probes as the other 4B pilots and without the limit's sentence.
It shows whether new lineages part as the two warmup members did and whether one that gains keeps its gain.
Its preparation and first member, life1, run on card 2, with the afternoon pause.
life2 and life3 start on cards 0 and 1 when h1 and h2 end.

h4, the second member at 2.5e-5 of the horizon pilot, was stopped in its first probe to free card 2 for this.
The lowest rate is the least promising of the three and a second seed there would have told least.
h3, the second member at 5e-5, runs on card 3.

## Zenith: two jobs instead of four, and a copy machine without a card

- With four jobs the platform stopped one of ours 27 times between midnight and 10:56 UTC. low2 never finished its first probe, and low1's probe at step 15 was cut off again and again.
- At 10:56 UTC the total was cut to two jobs, low1 and low3, the two members with the limit's sentence. low4 is paused at step 4 and low2 with nothing. They resume only if two jobs prove steady.
- In the first four and a half hours after the cut there were three stops: low1 after 8 and after 36 minutes, low3 after 3.1 hours. The first came while we held exactly the share the queue reports, so holding more than the share is not the whole reason for stops. None followed between 12:19 and 15:28 UTC.
- low1 finished its probe at step 15 and committed step 16 at about 15:25 UTC. low3 is in its own.
- The CPU-only copy machine `evotaste-sync` was admitted on the 35th check and created at 10:41 UTC. It costs no card-hours. Its first session of ten minutes does not settle whether a session of it comes with stops, because jobs were being stopped all through that hour. Sessions therefore still avoid our probes.
- The session tools now arm a stop timer before the machine starts and read a new machine's identity from the creation's own record, after the machine list lagged and left the new machine about 80 seconds without a timer.
- Card-hours: 28.50 of 168 used this week.

## What grows in a member's answers

A first answer is reasoning followed by a program. Measured on the first answers of training episodes:

| member | step | tokens | reasoning, characters | returned program, characters | code blocks per answer |
|---|---|---|---|---|---|
| warm4 (1e-4, gained) | 0 | 2,078 | 4,400 | 2,060 | 1.8 |
| | 10 | 4,680 | 14,100 | 850 | 3.9 |
| | 29 | 4,446 | 11,800 | 1,160 | 4.3 |
| warm3 (1e-4, lost) | 0 | 2,741 | 6,900 | 1,970 | 2.2 |
| | 29 | 4,329 | 12,800 | 970 | 3.7 |
| h1 (5e-5) | 0 | 1,881 | 4,300 | 2,320 | 1.7 |
| | 50 | 2,381 | 5,500 | 1,370 | 2.2 |
| | 119 | 3,260 | 8,300 | 1,330 | 2.0 |

- The reasoning grows to two or three times its length and the returned program shrinks to about half. Both happen in every member looked at, whether it gains or loses, and faster at the higher rate.
- The longer reasoning is not repetition. The share of repeated lines stays near 0.1. Members weigh alternatives, work examples by hand and write more drafts of the program before the final one.
- So the answer limit is reached by deliberation, not by long programs, and the shorter programs fit the falling share of programs with an improvement phase.

This is one more lesson that all members share, as "programs that run" was in the long run. Whether lineages differ in what they do inside the longer reasoning is not yet measured.

## The 27B at low rates, step 15: no gain yet and no loss

Both probes came back in a copy session of the CPU machine at 16:10 UTC. The run report is `results/refine-low-rate/run-report/report.txt`.

| member | rate | training at 0, 15 | change (se) | selection at 0, 15 | first answers cut off at 0, 15 | returns the given program at 0, 15 |
|---|---|---|---|---|---|---|
| low1 | 5e-5 | 0.664, 0.694 | +0.031 (0.025) | 0.609, 0.661 | 22%, 32% | 14%, 12% |
| low3 | 2.5e-5 | 0.698, 0.694 | −0.004 (0.025) | 0.647, 0.688 | 20%, 19% | 15%, 9% |

- Neither change on the training families is outside the noise of a probe. Probes of the untrained model under different seeds range from 0.647 to 0.715 there.
- Neither member lost, where every member at 1e-4 and 2e-4 had lost by step 15. With a warmup of ten steps these members have had only about five steps at their full rate.
- low1's later answers finish more often: 61 to 66% are running programs at step 15, against 49 to 56% at its start.
- In training low1's first answers have grown from 2,500 to 4,800 tokens by step 16, with a third cut off in each of its last three steps looked at. low3's stand at 3,900 with 38% cut off at step 14. Both are on the way the faster members went, more slowly.

Zenith with two jobs. The five jobs stopped since the cut held their card for 0.13, 3.11, 0.60, 3.72 and 3.37 hours. In the night with four jobs 22 of 24 held theirs under 1.8 hours. So two jobs is the steadier setting and it stays. Even so low1 advanced six steps and one probe in fourteen hours. At that pace a 27B member needs about two weeks for 150 steps, so the 27B on Zenith remains a side line and cannot carry a population.
