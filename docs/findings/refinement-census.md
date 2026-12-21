# The refinement census

This page reports what was measured, without any training, between the long-horizon run and the proposal for the next one ([design/refinement-run-proposal.md](../design/refinement-run-proposal.md)). The question was whether a model improves its program when it is told what the sandbox made of it. It was put on 19 and 20 December 2026 to the untrained 4B, 9B and 27B models and to three adapters of the long run.

The short answer has five parts.

- **A turn with feedback is worth no more than a fresh attempt.** That holds for the untrained 4B and 27B and for the trained 4B adapters. Where most of the 27B's first answers are complete, four fresh attempts beat an episode of four turns by 0.04. Only the 9B gains from feedback, by repairing programs that do not run.
- **The 27B is a far better programmer than the 4B, and its revisions are aimed.** When its revision of a working program runs, it is better about half the time and worse about a fifth of the time. The 4B mostly writes the same program again.
- **Training on single attempts did not teach the long run's members to use feedback**, and most of what it bought on unseen families can be had from the untrained model by drawing four times.
- **A given valid starting program takes zeros out of an episode's score.**
- **A capable model needs room to reason before its program.** Told to be brief, the 27B writes programs that do not run.

## The measurement

An episode is one conversation about one problem. At each turn the model writes a complete program. The program is run on two practice instances, and the next message tells the model what came of it: on each instance the score and what 0.3 and 1 stand for, the objective value beside the trivial and the reference value, the processor time used against the limit, or what went wrong. It also says which program is the best so far and that this is the one that counts. The episode returns the program with the best practice score, the latest on ties. That program's score on the problem's four hidden instances, which the model never sees, is the episode's score.

Every census runs 8 episodes of 4 turns on 72 fixed problems: four of each of the twelve training and six selection families. No blind family is used. Intervals are 95% intervals from a bootstrap over problems within families.

The program returned after k turns is the best of k programs, so a gain over the first turn can be nothing but choosing among more attempts. The control is therefore the best of the first attempts of k different episodes, chosen by the same rule. What feedback adds is the difference between the two.

One thing has to be kept out of that difference. An answer that reaches the token limit is cut off and has no program. Models that reason at length lose many first answers this way and few later ones. The 27B's first answer is cut off in 32 to 53% of cases and its fourth in 2 to 5%. A control drawn from all first answers carries that handicap and credits feedback with it. The figures below therefore set like against like: only the episodes whose first answer was complete, against the best of as many complete first attempts, over the problems that have enough of them. The plain figure is given beside it.

## A turn with feedback is worth a fresh attempt

After four turns, on hidden instances.

| Census | Episode's score | Feedback adds, like against like | Problems | Plain figure |
|---|---|---|---|---|
| 4B, untrained | 0.436 | −0.038 (−0.053 to −0.025) | 69 | −0.025 |
| 4B, untrained, given program | 0.489 | −0.022 (−0.038 to −0.005) | 59 | −0.009 |
| 4B, wide member at step 300 | 0.533 | −0.004 (−0.018 to 0.010) | 72 | −0.004 |
| 4B, m16 at step 300 | 0.509 | −0.008 (−0.019 to 0.002) | 72 | −0.008 |
| 4B, m14 at step 300 | 0.457 | +0.001 (−0.011 to 0.014) | 72 | +0.001 |
| 9B, untrained, given program, brief answers | 0.507 | +0.064 (0.036 to 0.093) | 67 | +0.077 |
| 9B, untrained, given program, short plan | 0.513 | +0.025 (0.002 to 0.050) | 64 | +0.057 |
| 27B, untrained | 0.632 | +0.008 (−0.011 to 0.028) | 63 | +0.057 |
| 27B, untrained, given program | 0.667 | +0.005 (−0.023 to 0.037) | 43 | +0.081 |
| 27B, untrained, given program, answers up to 6,144 tokens | 0.684 | −0.041 (−0.060 to −0.020) | 67 | +0.007 |

- The 4B does slightly worse with feedback than with fresh attempts, under two wordings of the feedback, with and without a given program, and under two system sentences.
- The 27B does no better with feedback. Its plain figure of +0.06 to +0.08 is made by the cut-off first answers. At the usual limit of 4,096 tokens the like-against-like figure is zero, on the 43 problems that have four complete first answers. At 6,144 tokens two thirds of first answers are complete, the figure rests on 67 problems, and it is −0.04: the best of four fresh attempts scores 0.746 there and an episode 0.705. On the selection families it is −0.09.
- The 9B gains 0.03 to 0.06. More than half of its first programs do not run, and with the crash message in front of it the share that run rises from 43% of its complete answers at the first turn to 56% at the fourth.

## How the models revise

That a turn is worth a fresh attempt does not mean the models ignore the feedback. The table is for episodes with a given program.

| Untrained model | Complete answers that run, first and fourth turn | Mean score of valid programs, first and fourth turn | A revision of a working program, when it runs: better, same, worse |
|---|---|---|---|
| 4B | 76%, 80% | 0.48, 0.50 | 21 to 33%, 41 to 67%, 12 to 26% |
| 9B, short plan | 43%, 56% | 0.50, 0.56 | 30 to 36%, 42 to 45%, 22 to 25% |
| 27B | 66%, 68% | 0.65, 0.70 | 45 to 57%, 26 to 33%, 17 to 23% |

- The 27B's revisions are aimed. A revision that runs is better than the program before it two to three times as often as it is worse, and its valid programs improve turn by turn.
- Two things keep its episodes from beating fresh attempts. A third of its complete answers do not run, at the fourth turn as at the first, because it rewrites the whole program at every turn. And a chain of revisions of one program varies less than fresh attempts do, while the episode returns a maximum.
- The 4B mostly repeats itself. Its revision has exactly the score of the program before it in 41 to 67% of cases.
- Choosing the returned program on two practice instances costs nothing. The 27B's returned programs score 0.667 on the hidden instances, and the best turn by hidden score would give 0.675.

## What single-attempt training bought

Episodes without a given program, for the untrained 4B and three adapters of the long run at step 300. "Repairs" is the share of programs that run after a first program that did not.

| 4B | First turn | Valid at first turn | Episode's score | Best of 4 first attempts | Repairs |
|---|---|---|---|---|---|
| Untrained | 0.302 | 0.64 | 0.436 | 0.461 | 0.45 |
| Wide member | 0.486 | 0.85 | 0.533 | 0.537 | 0.26 |
| m16, the harvested member | 0.476 | 0.87 | 0.509 | 0.517 | 0.16 |
| m14 | 0.421 | 0.84 | 0.457 | 0.456 | 0.23 |

- Training raised the first attempt and did nothing for the turns after it. A trained member repairs a program that does not run half as often as the untrained model does.
- Training concentrated the members. The best of four first attempts is 0.04 to 0.05 above one attempt for a trained member and 0.16 above it for the untrained model.
- On the selection families, which no member trained on, the untrained model's best of four first attempts scores 0.435. The trained members' single attempts score 0.28 to 0.36 there. Most of what 300 steps bought on unseen families can be had from the untrained model by drawing four times and checking on two practice instances.

## A given starting program

An episode can start from the family's trivial valid program, shown in the first message with its feedback. That program scores 0.3 by construction and counts until a turn beats it.

| Untrained model | Episode's score, without and with | Returned program runs on the hidden instances, without and with | Episodes that return the given program |
|---|---|---|---|
| 4B | 0.436, 0.489 | 85%, 99.7% | 23% |
| 27B | 0.632, 0.667 | 89%, 97% | 14% |

A failed attempt then costs a turn and not the episode. The few returned programs that do not run on the hidden instances passed on the two practice instances and failed on a hidden one.

## Room to reason

The system sentence of every run so far is "Reason step by step, then give your final answer in exactly the form the problem asks for." Under it the 27B's first answer runs to 3,300 tokens and half of them are cut off at 4,096. Two shorter sentences were tried, one asking for at most three sentences before the program and one for a plan of at most ten lines. The table is over the 16 problems that every setting finished, 128 episodes each, with a given program unless said.

| 27B, system sentence | Programs that crash, turns 2 to 4 | Tokens at first turn | Episode's score after 1, 2, 3, 4 turns |
|---|---|---|---|
| "Reason step by step" | 11 to 16% | 3,080 | 0.419, 0.556, 0.601, 0.649 |
| "Reason step by step", no given program | 11 to 21% | 2,328 | 0.334, 0.493, 0.567, 0.596 |
| Plan of at most ten lines | 22 to 27% | 2,367 | 0.389, 0.482, 0.533, 0.560 |
| At most three sentences | 52 to 55% | 2,014 | 0.358, 0.420, 0.468, 0.491 |

- Told to be brief, the 27B writes programs with syntax errors, type errors and index errors, and half of them crash. The reasoning is what keeps its programs running.
- Brevity saves it little. Its programs alone are 1,800 to 2,000 tokens.
- The 4B is the opposite case. Under the brief sentence its first answers are a quarter as long, none is cut off, and its episodes lose 0.03.
- The 9B writes until any limit under "Reason step by step": 94% of its first answers are cut off at 4,096 tokens and 91% at 6,144.

A larger answer limit loses fewer first answers. With a limit of 6,144 tokens 32% of the 27B's first answers are cut off where 53% are at 4,096, and its episodes score 0.481, 0.604, 0.656 and 0.684 after one to four turns against 0.410, 0.570, 0.633 and 0.667. Its first answers then average 4,100 tokens.

## Longer episodes

A census of the 27B with eight turns and four episodes per problem finished 48 problems of twelve families and then stopped, as it is built to, when one conversation outgrew the server's context of 32,768 tokens at its eighth turn. On those problems the episodes score 0.418, 0.529, 0.581, 0.618, 0.658, 0.672, 0.682 and 0.688 after one to eight turns. The second four turns add 0.07 where the first four add 0.32 over the given program. The prompt grows from 1,000 tokens at the first turn to 16,000 at the eighth on average, and to 28,000 at most. Since a turn is worth a fresh attempt, this is roughly what drawing eight times would give.

## Which families can tell programs apart

An auditor read the attempts of the 4B and the 27B family by family and ran the reference programs in the sandbox. For the six blind families of the long run, which are spent, it used the long run's blind evaluation.

- Every family has headroom. The standard reference programs score 0.67 to 0.76 and the strong ones 0.95 to 1.
- Seventeen of the 24 families can tell programs apart as they stand.
- Two statements invite a mistake. Generalised assignment says every instance has a valid answer, which invites a fallback that breaks a capacity: nearly all invalid programs of both models do this. In strip packing a third of the attempts sort the rectangles and return the corners in the sorted order, which the answer text does not rule out in so many words.
- In job shop the 4B's valid schedules nearly all land at the floor of the scale. The 27B's are spread.
- Graph colouring, bin packing and closest string are flat: nearly every valid program scores the same. The travelling salesman is weak for the 4B, whose programs are late in half the cases.

## How far a ranking by families can be trusted

The long run's evaluations give each of its sixteen members a score on twelve unseen families, six selection and six blind. Split at random into six and six, the two rankings of the members agree at 0.55 on average. By the usual formula for the reliability of a mean, a single family then has a reliability of 0.17, and ten, twelve and fourteen families would give 0.67, 0.71 and 0.74.

The member picked on some of the families was then scored on four others. Its lead over the median member there is 0.03 when two families make the pick and 0.04 when three to eight do, and it comes fifth of sixteen on average. More families steady the ranking, but they do not make the pick much better, because what separated these members was mostly particular to each family.

## Limits

- The censuses measure untrained models, and three 4B adapters trained on single attempts. Whether training on episodes teaches a model to make a turn worth more than a fresh attempt is not measured here.
- The like-against-like figure leaves out the problems with too few complete first answers: 29 of 72 for the 27B with a given program at 4,096 tokens, and 5 of 72 at 6,144. On the problems it keeps the scores are higher on both sides.
- The comparison of system sentences rests on 16 problems of four families, and the census with eight turns on 48 problems of twelve.
- One 9B model was tried. It is not in the repository's model profiles.

## Where the evidence is

Every census is a stage under `runs/<run>/refine/<tag>/` on the compute side, with its report and figures under `results/<run>/refine/<tag>/`. `python -m evotaste.refine report runs/<run> --tag <tag>`, with the code at the tag `single-attempt-engine-2026-12-21`, rebuilds a report; later code makes a census as an evaluation and cannot read these. The like-against-like figures are section 7 of the reports. The table of revisions was computed from the census records, pooled over answers. Sections 1, 3 and 5 of the reports give the same quantities as means over problems. The runs are `long-1` for the 4B, `base-9b` and `base-27b`. The auditor's notes on the families are `results/long-1/refine/family-usability.md`. The ranking analysis and the day-by-day record are in the logbook entries of 19 and 20 December.
