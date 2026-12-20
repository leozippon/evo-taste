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

The 9B uses feedback, but it is a weak programmer. Half of its programs do not run even at the fourth turn, its valid programs score about 0.5, and it ends where the untrained 4B ends (0.489 with a given program).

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

## What the proposed credit would carry

The next run's proposal credits each turn of an episode with the change in the episode's final score from that turn on. From the untrained 27B's census, with two episodes drawn per problem, the two differ in this credit in 81 to 84% of cases at the first two turns, 69% at the third and 46% at the fourth. The program chosen on the practice instances scores 0.632 on the hidden instances, and the best turn by hidden score would give 0.641, so choosing on practice instances costs nothing.

When the untrained 27B revises a program that works, the new program is better in 31% of cases, the same in 23%, worse in 12% and does not run in 34%.

## Costs measured for the proposal

- The long run's 4B worker held 17 members on one card. A late step took 14 minutes: 5 minutes of generation shared by all members, then 8 s of scoring, 3 s of checking and 17 s of update per member.
- The 27B needs two cards per worker, the server on one and the trainer on the other. It has only been trained on single-answer problems, at about six minutes per member and step with rows of at most 4,096 tokens. An episode with reasoning is a conversation of about 10,000 tokens.
- A census of the 27B, 2,304 answers, takes 5.5 to 6 hours on one card when the other cards are idle and about 8 when three such censuses run side by side.
- The training code credits whole attempts. A conversation fits it only as one row per turn with the earlier turns as the prompt.
- The system sentence is one constant used by training, probes, evaluation and the census. No run configuration or manifest records it.
