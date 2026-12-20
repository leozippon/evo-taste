# Project log, 20 December 2026

## The system sentence, corrected

Yesterday's entry called the sentence "Reason step by step, then give your final answer" a relic that cuts answers off. The censuses of the night say otherwise for a capable model: the reasoning is what keeps its programs running, and the remedy for cut-off answers is not a shorter answer.

Three sentences were tried on the untrained 27B, in episodes that start from the family's trivial program. The table is over the 16 problems that every setting finished (bandwidth, bin packing, black-box minimisation, facility location), 128 episodes each.

| 27B, setting | Programs that crash, turns 2 to 4 | Tokens at first turn | Returned after 1, 2, 3, 4 turns |
|---|---|---|---|
| Given program, "Reason step by step" | 0.11 to 0.16 | 3,080 | 0.419, 0.556, 0.601, 0.649 |
| No given program, "Reason step by step" | 0.11 to 0.21 | 2,328 | 0.334, 0.493, 0.567, 0.596 |
| Given program, plan of at most ten lines | 0.22 to 0.27 | 2,367 | 0.389, 0.482, 0.533, 0.560 |
| Given program, at most three sentences | 0.52 to 0.55 | 2,014 | 0.358, 0.420, 0.468, 0.491 |

- Told to be brief, the 27B writes programs that do not run: syntax errors, type errors and index errors, and text garbled inside the program. Half of its programs crash, against one in eight with its reasoning.
- The brief sentence saved it only a fifth of its tokens, because its programs are long: 1,800 to 2,000 tokens with about 300 characters of prose.
- The given program is worth 0.05 on these problems with the same sentence.
- The two pilots under the brief and the plan sentence were stopped by their process numbers once this was clear, and an 8-turn pilot that had started under the brief sentence was stopped and its empty stage removed.

The 9B was measured under both shorter sentences, on all 72 probe problems.

| 9B, given program | Programs that run at first turn | Returned after 1, 2, 3, 4 turns | Best of 4 first attempts | Feedback adds |
|---|---|---|---|---|
| At most three sentences | 0.28 | 0.352, 0.417, 0.466, 0.507 | 0.431 | +0.077 (0.056 to 0.096) |
| Plan of at most ten lines | 0.32 | 0.367, 0.436, 0.482, 0.513 | 0.457 | +0.057 (0.039 to 0.075) |

| "Reason step by step", limit of 6,144 tokens | 0.08 | 0.331, 0.443, 0.501, 0.535 | 0.369 | not readable |

The 9B uses feedback, but it is a weak programmer. Half of its programs do not run even at the fourth turn, its valid programs score 0.5 to 0.6, and it ends close to where the untrained 4B ends (0.489 with a given program). Under "Reason step by step" it writes until any limit: 91% of its first answers are cut off at 6,144 tokens, as 94% were at 4,096. Its later answers are shorter and fit, so the lead over fresh first attempts in that row measures the cut-offs and not the use of feedback. The 9B is dropped. Its model profile stays out of the repository.

Two censuses were logged as failed by their wrapper script although every chunk was written and nothing was wrong with them: this one and the full 27B census with a given program. The wrapper (`logs/long-1/seeded-census.sh`, outside the repository) was edited at 01:05 while both were running, and a shell reads its script as it goes, so each read the rest of a changed file when its census ended. Their reports were run by hand. A wrapper is not edited again while it runs.

`refine run --max-tokens N` gives a census another answer limit and records it (`4b9093b`).

## Which families can tell programs apart

An auditor read the attempts of the 4B and the 27B family by family and ran the reference programs in the sandbox (`results/long-1/refine/family-usability.md` on the compute side). It used only records that already existed. For the six spent blind families those are the long run's blind evaluation.

- No family is without headroom. The standard reference programs score 0.67 to 0.76 and the strong ones 0.95 to 1.
- **Generalised assignment.** The statement says every instance has a valid answer. That invites a fallback that breaks a capacity: 99 of 106 invalid programs of the 4B and all 72 of the 27B do this. The sentence should say that capacities are tight and that any breach scores 0.
- **Strip packing.** A third of the attempts sort the rectangles and return the corners in sorted order. The answer text should say "in the order of `rectangles`".
- **Job shop.** The 4B's valid schedules are nearly all at the floor of the scale, where any schedule more than about 56% above the reference lands. The 27B's valid programs score 0.01 to 0.75. It cannot be repaired without changing the answer format.
- **Flat families.** In graph colouring, bin packing and closest string nearly every valid program scores the same. The travelling salesman is weak for the 4B, whose programs are late in half the cases.

Seventeen of the 24 families can tell programs apart as they stand.

## How much a ranking by families can be trusted

The long run's evaluations give every member a score on twelve unseen families, six selection and six blind. Splitting the twelve at random into six and six, the two rankings of the sixteen members agree at 0.55 on average. That makes the reliability of a single family 0.17, and predicts 0.67 for ten families, 0.71 for twelve and 0.74 for fourteen.

The member picked on k of the families was then scored on four others. Its lead over the median member there is 0.03 with two families and 0.04 with three to eight, under the mean score and under the mean rank alike, and it comes fifth of sixteen on average. More families make the ranking steadier, but the pick is not much better, because what separated these members was mostly particular to each family.

## A correction: feedback is worth a fresh attempt, also to the 27B

The full census of the untrained 27B with a given program ended at 06:18: 0.410, 0.570, 0.633 and 0.667 after one to four turns on all 72 problems, against 0.632 after four turns without a given program. The returned program runs on the hidden instances in 96.7% of episodes.

Its report gave feedback a lead of 0.081 over the best of four first attempts, and 0.134 on the selection families. That lead is an artefact, and so is the 0.057 reported yesterday. With a given program the 27B's first answer is cut off at the token limit in 53% of cases, and its later answers in 14%, 6% and 5%. A cut-off answer has no program. The control drew its fresh attempts from first answers, cut-off ones included, so it carried a handicap that the later turns of an episode do not.

The report now gives the comparison a second time with like against like: only the episodes whose first answer was complete, against the best of as many complete first attempts, over the problems that have enough of them (`dce5673`). Every finished census was reported again.

| Census, after 4 turns | Feedback adds, as first reported | Like against like | Problems |
|---|---|---|---|
| 27B, no given program | +0.057 | +0.008 (−0.011 to 0.028) | 63 |
| 27B, given program | +0.081 | +0.005 (−0.023 to 0.037) | 43 |
| 4B, no given program | −0.025 | −0.038 (−0.053 to −0.025) | 69 |
| 4B, given program | −0.009 | −0.022 (−0.038 to −0.005) | 59 |
| 4B members at step 300 (wide, m16, m14) | −0.004, −0.008, +0.001 | unchanged, no answer is cut off | 72 |
| 9B, given program, at most three sentences | +0.077 | +0.064 (0.036 to 0.093) | 67 |
| 9B, given program, plan of ten lines | +0.057 | +0.025 (0.002 to 0.050) | 64 |

- For an untrained 27B a turn with feedback is worth what a fresh attempt is worth. The statements of yesterday and of this morning that the 27B uses feedback are withdrawn.
- The 9B alone gains, by repair: among its complete answers 43% run at the first turn and 56% at the fourth.
- The 27B's revisions are aimed all the same. When its revision of a working program runs, it is better in 57%, 48% and 45% of cases at turns two to four and worse in 17%, 18% and 23%. Its valid programs rise from 0.65 at the first turn to 0.70 at the fourth. The 4B's revision has exactly the same score in 41 to 67% of cases.
- What holds the 27B to the level of fresh attempts is that two thirds of its complete answers run at every turn, the fourth as the first, and that a chain of revisions varies less than fresh attempts do.
- With the larger limit of 6,144 tokens the plain figure itself shrinks to +0.007, as it should if the cut-offs made it (see below).

## What the proposed credit would carry

The next run's proposal credits each turn of an episode with the change in the episode's final score from that turn on. From the untrained 27B's census with a given program, with two episodes drawn per problem, the two differ in this credit in 86% and 88% of cases at the first two turns, 76% at the third and 53% at the fourth. The program chosen on the practice instances scores 0.667 on the hidden instances, and the best turn by hidden score would give 0.675, so choosing on practice instances costs nothing.

When the untrained 27B revises a program that works, the new program is better in 34% of cases, the same in 22%, worse in 14% and does not run in 30%.

## Larger limit and longer episodes

Two more censuses of the untrained 27B with a given program ran until mid-morning.

- **Limit of 6,144 tokens** (GPU 0, ended 10:00, all 72 problems). 32% of first answers are cut off, against 53% at 4,096, and first answers average 4,100 tokens. The episodes score 0.481, 0.604, 0.656 and 0.684 after one to four turns, against 0.410, 0.570, 0.633 and 0.667. The plain lead of feedback is +0.007 (−0.011 to 0.025). Like against like it is −0.041 (−0.060 to −0.020) on 67 problems, and −0.086 on the selection families: the best of four fresh attempts scores 0.746 and an episode 0.705. Where most first answers are complete, a chain of four turns is worth less than four fresh attempts.
- **Eight turns, four episodes per problem** (GPU 3, stopped 09:15). It finished 48 problems of twelve families and then stopped, as built, on a prompt of 28,752 tokens at an eighth turn, which left less than the answer limit in the context of 32,768. It is not resumed: the same conversation would stop it again. On the 48 problems the episodes score 0.418, 0.529, 0.581, 0.618, 0.658, 0.672, 0.682 and 0.688. The prompt reaches 16,000 tokens on average at the eighth turn.

All four cards are free from 10:00.

## Findings page and proposal

`docs/findings/refinement-census.md` reports the censuses. `docs/design/refinement-run-proposal.md` proposes the next run: eight copies of the 27B trained for 150 steps on episodes of four turns that start from a given valid program, credited turn by turn, ranked by mean rank over about fourteen selection families, with sixteen new families gated before a seeded draw into blind and selection, and a training pilot of four members before any long run. It states that untrained a turn is worth a fresh attempt, so that what the run can newly show is whether training changes that. Nothing is built or launched before the user decides.

## Costs measured for the proposal

- The long run's 4B worker held 17 members on one card. A late step took 14 minutes: 5 minutes of generation shared by all members, then 8 s of scoring, 3 s of checking and 17 s of update per member.
- The 27B needs two cards per worker, the server on one and the trainer on the other. It has only been trained on single-answer problems, at about six minutes per member and step with rows of at most 4,096 tokens. An episode with reasoning is a conversation of about 10,000 tokens.
- A census of the 27B, 2,304 answers, takes 5.5 to 6 hours on one card when the other cards are idle and about 8 when three such censuses run side by side.
- The training code credits whole attempts. A conversation fits it only as one row per turn with the earlier turns as the prompt.
- The system sentence is one constant used by training, probes, evaluation and the census. No run configuration or manifest records it.
