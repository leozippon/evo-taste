# Project log, 23 December 2026

## The gate read on the 27B

The usability gate on Zenith finished at 02:06 UTC: 960 episodes of the untrained 27B in two jobs, on the same fixed problems as the 4B gate (the two reports carry the same hash of the problems). It took 13 jobs, of which the platform stopped 11, most within minutes. The report is `docs/gate/usability-gate.yaml`.

- **Every family passes.** All eighteen new families and all twelve older selection families meet the four thresholds on the 27B. On the 4B eleven and eight do.
- **Three new families pass narrowly.** In graph-drawing 72% of episodes end at the given program and 88% of turns give no valid result. Sequence-alignment stands at 72% and 70%, circle-packing at 69% and 52%. The threshold for ending at the given program is 75%.
- **What a draw would give.** On the 27B's gate twelve blind and six new selection families, so eighteen selection families in all. On the 4B's gate seven blind and four, twelve in all. Eleven new and eight older families pass on both models.
- **The two models on the same problems.** The median family ends at the given program in 9% of the 27B's episodes against 31% of the 4B's. Its scores across episodes spread twice as wide (0.16 against 0.09), and half as many of its revisions leave the score unchanged (28% against 56%). The 27B has more turns without a valid result, 44% against 21% in the median family and more in 23 of the 30 families. So the environment tells the 27B's episodes apart far better than the 4B's, and the 27B has more to gain from programs that run and finish in time.

No draw is made before the check-in, because the gate that counts is the one of the model the long run uses.

## The 27B pilot: no gain at step 15, and answers growing into the limit

The records were copied back at 05:04 UTC with p1 at step 20, p2 at 14, p3 at 12 and p4 at 15 (110 files identical on both sides). The platform had stopped p2's job at 02:53 UTC after 12.8 hours, and its next job was stopped after three minutes, so p2 waits in the queue.

- **p1's probe at step 15.** Its score on the training families went from 0.715 to 0.691 (change −0.024, standard error 0.022) and on the selection families from 0.664 to 0.705. Neither is outside the spread of a probe. The share of its first answers cut off at the token limit rose from 30% to 51%, and of its fourth answers from 4% to 27%.
- **Three of four members grow into the limit.** The share of a step's answers that are cut off stayed at 2 to 3% for p1 until step 11 and reached 55% at step 20. For p2 it rose to between 48 and 60% by steps 11 to 14. For p3, at the higher rate, it went from 7% at step 7 to 86% at step 12, and its step reward fell from between 0.64 and 0.77 to between 0.43 and 0.50. Only p4, also at the higher rate, stays under 5%, with answers that grew from 1,900 to 3,100 tokens.
- **The same on the 4B, more slowly.** The twin's p3 at 1e-4 went from 1,700 to 5,700 tokens and 80% cut off over 30 steps, and its step reward fell from about 0.50 to 0.30. In the horizon pilot the two members at 5e-5 and 2.5e-5 went from 1,150 and 1,500 tokens to about 2,400 and 2,100 within 20 steps, with cut-offs still under 5% and the step reward flat.

So answers grow longer in nine of ten members across both models and all four rates, and where the growth reaches the answer limit the reward falls. That is too regular to be a lineage's own manner. An audit of the training records is under way to tell whether the credit asks for it, the update adds to it, or it is drift without a pull back. The pilots run on meanwhile, because the collapse of a member and whether it recovers is part of what they are for.

## Why answers grow: the audit of the training records

An independent audit read the records of the 27B pilot and the 4B twin, on the processor only. Its scripts and outputs are in the scratch folder `length-drift`. I recomputed its central number myself.

- **The weights favour shorter answers.** Over a step's trained rows, the weighted difference in answer length is negative in most steps of the members that grew: all 12 steps of the 27B's p3 (mean −263 tokens), 15 of 20 of its p1 (−139), 25 of 30 of the 4B's p3 (−168). The same holds for cut-off answers. So the credit does not ask for length.
- **It does not steer the next step.** The sign of that difference matches the sign of the change in mean length in 72 of 173 steps.
- **A cut-off answer costs little.** An episode whose first answer is cut off ends 0.039 lower than its pair on the 27B (177 pairs) and 0.029 lower on the 4B (166 pairs), about a sixth of a typical weight. A cut-off fourth answer has credit 0, like any turn that changes nothing. When both answers of a pair are cut off, the pair usually has no weight at all.
- **Each lineage grows in its own way.** The 27B's p1 moved its reasoning into comments inside the program (answers that open with a code fence went from 44% to 98%). Its p3 writes long coherent prose before any code. The 4B's p3 degenerated into repeated markup. The 4B's p4 dropped its markup and analysis and halved its programs. None of these manners is favoured by the weights.
- **Negative and positive weights carry the update about equally.** Negative weights hold 50 to 55% of a step's weight times tokens, and the rows they fall on are 1 to 9% longer.
- **The update's direction is right.** A test with the real model pins that an update raises what scored above its group and lowers what scored below.

So a member moves further at each step than its credit can steer it, in a direction of its own. What the records do not explain is why nine of ten members moved towards longer answers.

## Two tests of the update rule

Two member settings were added to the engine (`fa36384`): `credit: permuted`, which permutes each group's credits among its episodes before the weights are formed, and `weights: positive`, which leaves a turn below its group's mean out of the update instead of pushing it down. Ordinary members are unchanged.

Two runs on the 4B repeat the twin's two members at 1e-4 under the same seeds, stream and probes, so that their first steps start from the same episodes:

- `refine-permuted-4b`, members null3 and null4. Their updates have the same sizes and no relation to what the episodes earned. If they grow like the twin's members, the growth is made by the updates themselves.
- `refine-positive-4b`, members pos3 and pos4. If their answers do not grow, the negative weights are what makes them grow. This is also the candidate for the rule of the long run: a member that only learns from its own better attempts.

The positive run started on card 2 at 22:35 host time. That card belongs to another project between 14:40 and 17:10, so its chain stops a member at 14:25 and starts it again at 17:15. The permuted run starts on card 3 when the twin's last member ends. The start of the horizon pilot's third member on that card was cancelled for it. The launcher for such chains is `scripts/local/chain.sh`.

## The twin's last member ended without its final probe

The 4B twin's p3, the member that bloated at 1e-4, committed step 30 and then died in its probe at step 30 after 3 hours 49 minutes, on a request that waited more than the client's two hours for its answer. With answers near the limit a conversation reaches 20,000 tokens and more, and the server on a shared local card then holds only about five conversations at a time, at about 150 tokens per second. The member stays at step 30 with that probe untaken. It is not taken again: it would hold a card for four hours to measure a member whose step reward had already fallen from 0.49 to 0.30.

The twin's final report therefore has p3 at steps 0 and 15 only. Its other numbers are unchanged from the entry of 22 December.

For the long run this is the cost of a member that fails by length: it holds its card several times as long as a healthy one and can then die in a probe. A member that has failed should stop training, and the failure rule has to recognise this way of failing. That goes to the check-in.

## The horizon pilot at step 25

The member at 2.5e-5, h2, scored 0.519 on the training families and 0.520 on the selection families at step 25, against 0.490 and 0.481 at its step 0. Both horizon members' answers levelled off between steps 13 and 25, at about 2,200 to 2,500 tokens with under 5% cut off.

## A second 27B pilot at lower rates

The 27B pilot has not been run below 1e-4, and that is where the 4B learns. On the 4B both members at 5e-5 gained over 30 steps and the member at 2.5e-5 gained by step 25, while both at 1e-4 fell. On the 27B three of four members at 1e-4 and 2e-4 grew their answers into the limit within 20 steps. The lower rate does not depend on what the two tests of the update rule show, so it does not wait for them.

`refine-low-rate` (`configs/run/refine-low-rate.yaml`) repeats the pilot on the same stream and fixed problems with the pilot's four seeds, two members at 5e-5 and two at 2.5e-5. Each member has a pilot member with the same first step at a higher rate. It runs to 60 steps with probes every 15, so a gain at step 30 can be seen to hold or not. Low priority on Zenith, as before.

The platform has given the pilot three cards since 02:53 UTC and stopped every fourth job before it had its weights (p2's jobs lasted 196, 688, 179 and 1,176 seconds). The three cards are therefore used as follows.

- p1 (1e-4) and p4 (2e-4) run to step 30.
- p2 (1e-4) is dropped at step 14. By steps 11 to 14 half or more of its answers were cut off, which its training records already show.
- p3 (2e-4) takes its probe at step 15 and is then stopped. With 86% of its answers cut off it has failed by length, and the probe shows what the failure rule sees in such a member.
- The low-rate members take the cards as they come free.

## The two tests at step 10: the growth comes with the credit

Both tests have made ten steps, each against the twin's p3 under the same seed, stream and rate (1e-4). Mean answer length in tokens by step:

| Member | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| p3, signed weights | 1,707 | 2,146 | 2,602 | 2,768 | 3,003 | 2,914 | 3,340 | 3,412 | 3,261 | 3,316 |
| pos3, positive weights | 1,717 | 2,386 | 2,651 | 2,837 | 2,939 | 3,103 | 3,223 | 3,235 | 3,433 | 3,358 |
| null3, permuted credit | 1,719 | 623 | 539 | 538 | 479 | 356 | 382 | 308 | 285 | |

- Positive weights change nothing about the growth. pos3 grows like p3, with 7% to 14% of its answers cut off by steps 5 to 9, on half as many trained rows. The negative weights are not what makes answers grow.
- Permuted credit does not grow answers. null3 fell to a third of its length in one update and kept shrinking, to answers of about 300 tokens. Its step reward is 0.41 to 0.47 against p3's 0.46 to 0.56, and all its programs still run.
- The audit's verdict of noise therefore does not hold as it stands. With the credit shuffled the growth is gone, so the growth comes with what the episodes earned.

The first update explains the first change. At step 0 the update favoured the longer answer of a pair in p3 and pos3 (by 1,219 and 803 tokens, weighted) and the shorter one in null3 (by 838 tokens, by the chance of its permutation). Over twelve members on both models this measure at step 0 correlates 0.75 with the change in length from step 0 to step 1, and its sign agrees in nine. One update at 1e-4 moves mean answer length by hundreds of tokens, which fits an untrained model that answers in two ways, a short answer of 200 to 300 tokens that changes little and a long reasoned one.

Two things stay unexplained. After the first steps the updates of p3 and pos3 mostly favour the shorter answer of a pair and answers still grow. And on the 27B the first updates favoured the shorter answer in three of four members, answers first shrank, and they grew into the limit later. One lead: rows without weight, where both episodes earned the same, are the shortest in every step, so the answers an update raises are longer than the average answer even when they are shorter than their pair partner. A second audit of the records is under way on these questions.

This rests on one member per test. The second members, pos4 and null4, run when the first have finished.

## The second audit: the first update, and what it does not explain

The second audit of the records (notes under the scratch directory `length-mechanism`) reproduced the measurements above and found the following.

- The first update is a large move in eight of twelve members, 2 to 30 times the noise on the mean, and its direction follows what that one step's pairs favoured (correlation 0.73 to 0.78 for every form of the measure). At the second update the relation is weaker (0.53), and from the third on nothing predicts a step's change in length, with or without the optimiser's momentum, by turn or by model.
- The reason is in the configuration. The adapter's B matrices start at zero, so AdamW's first update moves every B weight by exactly the learning rate, whatever the size of its gradient. That one step is 22% of the adapter's size at step 15, and momentum keeps nearly half of it in the next step, then 30% and 21%. There is no warmup. No defect was found in the trainer: micro-batches add up to the full step, nothing is truncated, and raising and lowering an answer are symmetric.
- The later drift is still not symmetric. Ten of the eleven members with earned credit end with longer answers than at step 1. Late gradients are as inconsistent from step to step as pure noise, and yet the adapter's movement over steps 15 to 30 continues its movement over steps 0 to 15 (cosine about 0.33). Later turns grew relative to the first turn in eleven of twelve members. What drives this was not identified.
- On the 27B the early shortening was the prose before the code disappearing (in p1's later turns from 2,262 to 28 characters). The later growth started in turns 2 to 4 with longer programs, at steps where the credit favoured the longer later-turn answer.
- The member with permuted credit writes one code block without prose from step 1 on, a simple greedy method. Its share of turns that improve the program fell from 0.26 to about 0.17.

## The member with permuted credit at step 15

null3 scored 0.354 on the training families and 0.372 on the selection families at step 15, against 0.468 and 0.496 at its step 0. The twin's p3, with earned credit under the same seed and rate, went from 0.497 to 0.472 and from 0.488 to 0.457. Fifteen updates at 1e-4 without any relation to what the episodes earned cost a member about 0.11, and with earned credit about 0.03. So at this rate the damage that updates do by themselves outweighs what the credit teaches, and the credit makes up for most of it but not all. This is the case for a lower rate over more steps: halving the rate and doubling the steps adds up the same signal with less of the noise.

## The untrained 27B and the answer limit

At step 0 of the 27B pilot, 21% to 25% of first answers and up to 21% of second answers reach the limit of 6,144 tokens. On the 4B it is 4% of first answers and none later. The episode's words mention the limit only after an answer has been cut off. So the first thing the limit teaches the 27B is to drop its reasoning, which is what its pilot members did within three steps.

## Changes for new runs

Two changes to the engine are being made for runs prepared from now on. Prepared runs keep what they were frozen with.

- A warmup of the learning rate (`training.warmup`, steps over which the rate rises linearly, default 1 for the constant rate of today).
- The first message of an episode states the answer limit.

The lower-rate 27B run waits for both. Its preparation job had not been submitted. A test on the 4B at 1e-4 with warmup follows on card 2 under the twin's seeds. For that card pos3 is stopped after its probe at step 15 and pos4 is not run: positive weights grow answers like signed weights, and the twin's p3 shows where that ends.

## The two engine changes are in

Both changes are committed (`bd58321`, `04ac478`) and reviewed.

- `training.warmup` gives the update at step t the rate `lr * min(1, (t + 1) / warmup)`. The default of 1 is the constant rate, and every existing member's stored course still matches. History lines now carry the step's rate.
- The first message states the answer limit before the given program: "An answer may be at most 6144 tokens long, reasoning included. A longer one is cut off and its program is not run."
- A run now plays the words frozen into its config when it was prepared. Until now the frozen copy was only a check against the code's words, so any change of the words would have stopped every prepared run. All prepared runs here have the old words, so their prompts, probes and evaluations are unchanged. Running `prepare` again on an existing run refuses.

Base probes of runs prepared from now on are not directly comparable with earlier ones or with the usability gate's census, which were read under the old words. Each new run's own base probe is its reference, and it shows what the sentence does to the untrained model.

Two runs use the changes.

- `refine-low-rate` on Zenith now has a warmup of ten steps. Revision `4bbca41` is being deployed and the run prepared on the card p3 freed.
- `refine-warmup-4b` repeats the twin's two members at 1e-4 with a warmup of ten steps. warm3 runs on card 2 when pos3 has been stopped after its probe at step 15, and warm4 on card 3 after the permuted run.

On Zenith p3 was ended at step 16 with its probe at step 15 recorded, and p1 was stopped by the platform after 5 hours at step 27 and resubmitted.

## The 27B member that failed by length, at step 15

p3 of the 27B pilot (2e-4) was ended at step 16. Its probe at step 15 took 116 minutes.

| Measure | Step 0 | Step 15 |
|---|---|---|
| Training families | 0.704 | 0.573 |
| Selection families | 0.645 | 0.478 |
| Episodes that return the given program | 10% | 42% |
| Answers cut off, turns 1 to 4 | 30%, 8%, 6%, 5% | 40%, 98%, 80%, 71% |

The fall on the training families is 0.131 with a standard error of 0.032. The member was still active by the run's rules, so the failure rule does not see this way of failing. Its records are here and its checkpoint is removed on the platform, where 18.56 GiB are now free.

The platform's share for low-priority jobs was 2 cards at 11:59 UTC. It stopped p4 after 3.5 hours at step 22 and p1 after 5 hours at step 27, and at 12:06 none of our three jobs (p1, p4 and the preparation of `refine-low-rate`) held a card.

## The members with permuted credit: the end of the first and the first update of the second

null3 finished its 30 steps. Its probe at step 30 gives 0.390 on the training families and 0.370 on the selection families, after 0.354 and 0.372 at step 15 and 0.468 and 0.496 at step 0. So the loss came in the first fifteen updates and did not grow afterwards. Its answers shrank to about 180 tokens by step 15 and grew again to about 320 by step 30. Half of its episodes returned the given program in steps 10 to 19 and 40% in steps 20 to 29.

null4 is the second member under permuted credit (seed 504) and the first member the second audit had not seen. The audit's claim was that the sign of the step-0 pair difference gives the direction of the first change in length. Its step-0 records were read before any later step (`first_step.py` beside the audit's notes).

- At step 0 its answers average 1,291 tokens, and the update favoured the shorter answer of a pair by 183 tokens over 22 weighted pairs.
- The prediction was shorter, and answers fell to 730 tokens at step 1 and to about 480 by steps 7 to 10.

The sign held, which makes ten of thirteen members. The size does not follow the measure: null4 lost as large a share of its length as null3 from a pair difference a fifth as large. With two members under permuted credit, both shorter, it is open whether a first update without relation to reward shortens answers whatever its pairs favour. The warmup members answer the practical question, since their first update is a tenth of the size.

## Zenith ended two waiting requests, and the supervisor now resubmits them

At 13:57 UTC the platform ended the requests of p1 and p4 with HTTP status 503 while both still waited for a card. No job existed, so nothing was lost: p1 stays at step 27 and p4 at step 22. The supervisor's rule for a submission the platform could not create was to leave the member for a person to look at, so it stopped with both members left.

The meaning of this end is now recorded (`8789649`). A creation the platform fails with a status of 500 or more is the platform's fault and counts as a stop after zero seconds: the member is submitted again after the same growing wait as after a quick stop. A failed creation with any other status is still left. The ledger records each creation's status and end time. The supervisor was restarted at 14:09 UTC, p1 was submitted at once and p4 after its wait.

The preparation of `refine-low-rate` got a card at 13:35 UTC after waiting 1 hour 29 minutes and is running. At 14:11 the queue reported a share of 2 cards.

## The member with positive weights at step 15

pos3 scored 0.465 on the training families and 0.464 on the selection families at step 15, against 0.474 and 0.483 at its step 0. The twin's p3, with signed weights under the same seed and rate, went from 0.497 to 0.472 and from 0.488 to 0.457. Both lose a little, and the difference between them is within the noise of a probe. Their answers grew alike over the fifteen steps, from about 1,700 tokens to 3,400 to 3,600, with about a tenth of the answers cut off by the end. The probe took three hours, as p3's did, because long conversations fill the server's cache.

Learning only from the better attempts is therefore no remedy for the growth and no better update rule at this rate. pos3 was stopped after this probe as planned, pos4 is not run, and card 2 went to the warmup test, whose preparation started at 08:45 host time.

## The horizon pilot at step 50

Both 4B members of the horizon pilot have made 50 of their 150 steps and neither grows its answers into the limit. Scores from the run report (`results/refine-horizon-4b/run-report/report.txt`), with the change on the training families since the member's own step 0, paired by problem:

| Member | Rate | Training, steps 0, 25, 50 | Change at 50 (standard error) | Selection, steps 0, 25, 50 |
|---|---|---|---|---|
| h1 | 5e-5 | 0.484, 0.504, 0.526 | +0.042 (0.023) | 0.488, 0.487, 0.512 |
| h2 | 2.5e-5 | 0.490, 0.519, 0.535 | +0.045 (0.016) | 0.481, 0.520, 0.499 |

- Both rise on the training families at every probe, and the step rewards have an upward trend (h1 +0.006 per ten steps with a standard error of 0.002, h2 +0.003 with 0.003). On the selection families both stand about 0.02 above their start, which is within the noise of a probe.
- Fewer episodes return the given program: 28% to 23% in h1 and 25% to 21% in h2.
- More of the returned programs have an improvement phase. Over both members the share went from 19% to 32% on the training families and from 25% to 34% on the selection families, and local search from 38% to 49% and from 39% to 47%.
- Their programs use more of the time limit: 6% to 9% in h1 and 8% to 9% in h2. h2's revisions keep more of the previous program (0.53 to 0.61).
- First answers are cut off in 2% of cases in h1 and 11% in h2, against 8% at the start, and almost never in later turns.
- A step takes 16 to 20 minutes per member on one card, of which the episodes take 10 to 12 and the update under 3. The proposal's estimate for the 4B was 6.

These are the first gains in the episode environment that hold for 50 steps, at a quarter and an eighth of the rate at which the 27B pilot's members failed. They are small, on two members, and the selection families do not yet confirm them.

## The low-rate 27B run is prepared and its first member waits for a card

The preparation of `refine-low-rate` succeeded on Zenith at 16:56 UTC on revision `4bbca41`. Its job waited 1 hour 29 minutes for a card and ran 3 hours 21 minutes: 63 minutes for the weights (2 from the cache, 61 to fetch and verify the rest) and 2 hours 16 minutes for the preparation itself with the base probe. The trainer's check against the server passed at step 0 (mean absolute difference per token 0.012 against a limit of 0.03).

Its supervisor started with a limit of one job, so that the project holds or waits for three jobs in all with p1 and p4 of the first pilot. low1 was submitted at 16:57 UTC. The limit rises as p1 and p4 finish.

Between 13:56 and 15:04 UTC the platform ended six of our waiting requests with a 503, three each of p1 and p4. Both got a card after their next wait, p1 at 15:38 and p4 at 16:06. p4's job was then stopped after 35 minutes, all of them spent fetching weights, and was created again at 16:46.

## p4 of the 27B pilot ended at step 22

p4 (2e-4) was ended at step 22 by decision at 17:15 UTC. The platform had stopped its job twice in a row after 35 and 20 minutes, each time while it was still fetching weights and was the newest of three jobs we held. Its rate is out of the running since p3 failed by length at the same rate, so its eight remaining steps were not worth the cards. Its records up to step 22 and its probe at step 15 are kept.

The low-rate supervisor now places one member at each rate first: low1 (5e-5) has a card since 16:59 UTC, and low3 (2.5e-5) waits for one. With p1 of the first pilot at step 27 that makes three jobs. low2 follows when p1 is done.

## What the answer limit's sentence does to the untrained models

The base probes of the two new runs are the first under the first message that states the answer limit. Each is set against every earlier base probe and step-0 probe of the same model, on the problems they share.

On the 4B the sentence changes little. The base probe of `refine-warmup-4b` scores 0.505 on the training families and 0.493 on the selection families, at the upper end of twelve earlier probes (0.463 to 0.497 and 0.460 to 0.496). First answers are somewhat longer (2,674 tokens against 2,019 to 2,355), 10% are cut off (4% to 9% before), and the shares of running programs are as before.

On the 27B it has a cost. The base probe of `refine-low-rate` is set against the first pilot's base probe and its four members' probes at step 0, on 72 common problems.

| | Five probes without the sentence | The probe with it |
|---|---|---|
| Training families | 0.676 to 0.715 | 0.647 |
| Selection families | 0.628 to 0.692 | 0.685 |
| First answers cut off | 30% to 39% | 25% |
| Second answers cut off | 5% to 9% | 15% |
| Running programs, turns 2, 3, 4 | 60% to 69%, 58% to 69%, 61% to 73% | 46%, 58%, 57% |
| Crashes, turns 2, 3, 4 | 10% to 12%, 8% to 14%, 4% to 15% | 18%, 20%, 19% |

Against the first pilot's base probe the difference in episode score is −0.035 over all problems (standard error 0.022) and −0.050 on the training families (0.026). The first answers that finish have 2,100 characters of reasoning before the code where they had 3,500, and 12% of them have no closed code block against 5%. The crashes are mostly slips of syntax (20 syntax errors against 3), some with the model's doubts written into the code.

So the sentence buys a quarter fewer cut-off first answers at the price of less reasoning and more programs that do not run, which is what telling the 27B to be brief did in the census. This is one probe. The step-0 probes of low1 and low3 are two more under the same words and decide whether it holds. If it does, the limit itself is the 27B's problem in this environment, with or without the sentence: a third of its first answers overrun it, and what the model does to stay under it costs it programs that run. The 4B hardly touches the limit.

## The warmup test's first steps, and how long answers get at each rate

warm3 (4B, 1e-4 after a warmup of ten steps, seed 503) has made its first four steps at rates of 1e-5 to 4e-5, as the schedule says. Its base probe is 0.505 and 0.493 and its own probe at step 0 is 0.500 and 0.475.

Its answers grow from the start all the same: 1,504, 1,723, 1,915 and 2,292 tokens, while the share of episodes that return the given program falls from 33% to 12% and the step reward stays near 0.50. The warmup removes the one large first move and not the growth.

The members at lower rates show where that growth can stop. Mean answer length in tokens:

| Member | Rate | Start | Steps 10 to 20 | Later |
|---|---|---|---|---|
| p3 of the twin | 1e-4 | 1,707 | 3,300 to 4,500 | 5,700 at step 29, 80% cut off |
| p2 of the twin | 5e-5 | 1,194 | 2,400 to 2,500 | 2,300 at step 27 |
| h1 | 5e-5 | 1,147 | 2,100 to 2,600 | 1,750 at step 60 |
| h2 | 2.5e-5 | 1,494 | 1,900 to 2,300 | 2,350 at step 55 |

At 5e-5 and below, answers grow to about 2,300 tokens within twenty steps and stay there or come back down, far from the limit of 6,144. At 1e-4 they keep growing into it. Whether warm3 stops at the lower level once its rate reaches 1e-4 at step 9 is what its next steps show.

## The sentence is withdrawn, and the second 27B pilot is split

low1's probe at step 0 is the second probe of the untrained 27B under the sentence, and it agrees with the base probe: 0.664 on the training families and 0.628 on the selection families, first answers cut off in 21% of cases, and crashes in 15%, 19% and 17% of turns 2 to 4. Over turns 2 to 4 the two probes with the sentence crash in 17% and 19% of answers and the five without it in 7% to 13%. Their episode scores over all 72 problems are 0.652 and 0.660 against 0.661 to 0.698.

Decisions:

- The sentence is taken out of the first message for runs prepared from now on (`4c4f2d3`). A newly prepared run's words are again exactly those of the runs before 23 December, so the usability gate and the census are valid references without a new reading. The two runs prepared with the sentence keep it, since a run plays its frozen words: every recorded turn of `refine-warmup-4b` was rebuilt under the changed code and matched.
- The second 27B pilot is split. `refine-low-rate` keeps low1 (5e-5) and low3 (2.5e-5), with the sentence. A new run, `refine-low-rate-plain`, holds low2 (5e-5) and low4 (2.5e-5) under their seeds, without it. It is prepared on Zenith when p1's card is free.
- Four jobs of ours may now hold or wait on Zenith at once. The cache holds a third of the weights again, which halves a job start.

On Zenith, p1 of the first pilot committed step 30 at 18:50 UTC and is on its final probe. low1 committed its first step at 19:49 UTC with a rate of 5e-06, as the warmup says. Downloads there are capped at about 12.5 MB/s in total, which eight connections already reach, so the fetch tool stays as it is.

## Warmup test at 1e-4: both members grow their first answers

Read at 15:50 host from the episode records, before either member's step-15 probe.
Lengths are the mean tokens of the first answer of an episode, with the share cut off at the limit in brackets.

- warm4 (seed 504): 2,078 (4%) at step 0, 3,400 to 4,600 at steps 5 to 8, and 4,400 to 4,700 (29 to 42%) at steps 9 to 13, where the rate is 1e-4.
- warm3 (seed 503): 2,741 (12%) at step 0 and 3,700 to 4,200 (12 to 29%) at steps 6 to 8. It is paused for the afternoon at step 9.
- Their twins without warmup, at the same rate and seeds: p3 grew to 5,000 (46%) by step 13 and 5,800 (79%) by step 17. p4 went the other way, from 2,470 to under 2,000 by step 19.
- h1 at 5e-5 stays between 2,900 and 3,700 (4 to 21%) over its first twenty steps.

Later answers of an episode stay shorter under warmup so far (1,700 to 2,000 tokens for warm4 at step 13, against 3,000 for p3).

Reading, to be checked against the probes at steps 15 and 30.
Without warmup the first update is one large move that can send a member either way, which is why p3 and p4 parted.
With warmup that move is gone and both members drift the same way, towards longer first answers.
So the drift towards length is the systematic part of the update at this rate, and warmup does not remove it.
The remedy is the lower rate, not the warmup.
The warmup members were also told the answer limit in their first message, which the twins were not, so this comparison is not clean on that point.

## p1 finished on Zenith, and the CPU machine was refused

p1's job ended with success at 22:44 UTC after repeating its final probe, which the stop at 19:50 had cost 2 h 53 min.
The one creation call for the CPU-only copy machine was refused before dispatch for lack of CPU capacity, and nothing was created.
The platform developer now waits on the read-only admission check, at most every ten minutes for three hours, and sends the same creation once when it admits the request.
No session of the A100 machine is held while the plain run's preparation runs or while one of our jobs is in a probe.
p1's records, its step-30 probe and its kept adapter stay on Zenith until a session exists.

## Horizon pilot at step 75: the gain at 5e-5 keeps rising

The run report at step 75 is in `results/refine-horizon-4b/run-report/report.txt`.
Scores are means over the 48 probe problems of each role, with the change since the member's own probe at step 0 paired by problem.

| member | rate | training at 0, 25, 50, 75 | change at 75 (se) | selection at 0, 25, 50, 75 |
|---|---|---|---|---|
| h1 | 5e-5 | 0.484, 0.504, 0.526, 0.549 | +0.065 (0.022) | 0.488, 0.487, 0.512, 0.523 |
| h2 | 2.5e-5 | 0.490, 0.519, 0.535, 0.528 | +0.038 (0.019) | 0.481, 0.520, 0.499, 0.521 |

- h1 gains about 0.02 per 25 steps without a sign of levelling, and returns the given program in 19% of episodes against 28% at its start.
- h2 has not gained since step 50 and returns the given program as often as at its start (24%).
- The families never trained on gain about half as much as the training families for h1 and as much for h2.
- First answers are cut off in 5% (h1) and 11% (h2) of probe episodes, as at the start.
- The two lineages now differ in how they work. h2 keeps 61% of its revisions against 50% for h1 (lineage share 0.16 on training families, p 0.001), and 43% of its returned programs on selection families have an improvement phase against 26% (share 0.08, p 0.015). With one member per rate this cannot be told apart from the rate.

A member costs 15 to 20 minutes per step.

The run's other two members, h3 (5e-5) and h4 (2.5e-5), are queued behind the warmup members on cards 3 and 2.
They give a second seed at each rate, which separates rate from lineage and shows whether two lineages at the same rate part in method.

## Where the horizon members' gain lies, by turn

Read from the probe records: the mean hidden score of the program that counts after each turn, over the 96 probe episodes of a role.

| | after the first answer, over the given program | added by answers two to four |
|---|---|---|
| base, training | +0.123 | +0.045 |
| h1 at steps 0, 25, 50, 75, training | +0.121, +0.151, +0.156, +0.166 | +0.063, +0.053, +0.070, +0.083 |
| h2 at steps 0, 25, 50, 75, training | +0.119, +0.162, +0.166, +0.160 | +0.070, +0.058, +0.069, +0.068 |
| h1 at steps 0, 25, 50, 75, selection | +0.113, +0.124, +0.133, +0.152 | +0.075, +0.063, +0.078, +0.071 |
| h2 at steps 0, 25, 50, 75, selection | +0.141, +0.135, +0.124, +0.135 | +0.040, +0.085, +0.075, +0.086 |

About two thirds of h1's gain on the training families is a better first program (+0.045) and a third is what its later answers add (+0.020).
h2's gain on the training families is all in the first program.
On the selection families the split is within the noise of 96 episodes.
So far the members mostly learn to write a better first program, which is the outcome the proposal names as the first risk to H6.
