# Open-task pilots

Earlier rounds ended with the finding that problems with one correct answer give a lineage nothing but manner to make its own ([scale.md](scale.md)). This page reports the first measurements on open tasks, problems that ask for a program and pay for the quality of its results ([design/open-tasks.md](../design/open-tasks.md)): a census of untrained models and one short training pilot, both of 29 November 2026. They used the first eight families; none touched a blind family.

The short answer: open tasks have what single-answer problems lack, and forty steps of training are far too few to see what a lineage makes of it. In that time every lineage learned the same first lesson, to write programs that run, on the families it trained on only; under that common lesson the lineages had just begun to differ in method.

## What untrained models do

The 4B and 27B models each attempted 64 problems of eight families eight times.

| | 4B | 27B |
|---|---|---|
| Attempts that run and return a valid answer | 77% | 57% |
| Mean score of valid attempts | 0.52 | 0.71 |
| Best of eight attempts, against the mean of all eight | 0.64 against 0.40 | 0.80 against 0.40 |
| Problems whose valid attempts span more than 0.1 in score | 83% | 54% |
| Two valid attempts use different methods, by the judge | 28% | 27% |
| The same, as readers count it | about a quarter | about three in ten |

- **A model's own attempts differ in method**, twenty times as often as on single-answer problems (1 to 1.5% there). Here the judge is the conservative party: readers confirm nearly all the differences it reports and find more.
- **Attempts differ in reward**, so a reward can tell them apart: on most problems the best of eight attempts is clearly better than the typical one.
- **Method is part of the reason.** Most programs apply a simple construction rule and stop. Some go on to improve their answer by search. Measured by running each program with a record of what it would have returned after its construction, a working improvement phase lifts the score from 0.26 to 0.57 for the 4B and from 0.50 to 0.74 for the 27B.
- **The intention is commoner than the skill.** The 4B writes an improvement phase in a fifth of its valid programs, almost only in two families. The 27B writes one in half, and a quarter of those do nothing: a local search placed after a construction that leaves it no move, a refinement whose result is never used.
- **The 27B loses a quarter of its attempts to the token limit**, as on single-answer problems.

## Forty steps of training

Eight lineages of the 4B model, started from the bare model, trained plainly for 40 steps on five families and were compared on those five (on settings never trained on) and on three families never trained on. Each was evaluated eight times on 64 problems.

| | Base model | Lineages at step 40 |
|---|---|---|
| Score, training families | 0.40 | 0.58 to 0.64 |
| Programs that run, training families | 68% | 91 to 99% |
| Score of valid programs, training families | 0.58 | 0.60 to 0.66 |
| Best of eight, training families | 0.65 | 0.61 to 0.68 |
| Score, families never trained on | 0.36 | 0.29 to 0.38 |

- **Training works and is fast**: +0.19 to +0.25 on the training families, most of it by step 20.
- **What was learned is validity.** Nearly every program now runs; the quality of a program that runs moved little, and the best of eight attempts did not move at all. The lineages became reliably ordinary.
- **Nothing carried over** to the three families never trained on: −0.07 to +0.02.
- **On the families trained on, method converged.** Two attempts by one member differ in method or variant in 9% of pairs, against 50% for the base model; two lineages, in 25%.
- **Under that convergence, lineages had begun to differ.** The base model improves its answer in 6% of its valid programs on the training families. Seven lineages dropped to between 0 and 3%. One rose to 15%, almost all of it working, and it has the highest training score. On the families never trained on, where the base model improves its answer in 40% of programs, the lineages range from 11% to 51%, and the lowest has the lowest score there. On the training families, the share of the variation in whether a program has a working improvement phase that lies between lineages was 0.03 at step 20 and 0.10 at step 40, both far beyond shuffled labels.
- **Answers shrank** from about 1,400 tokens to between 200 and 800: the lineages stopped explaining and wrote the program.

## What this says

- **The substrate is there.** On open tasks a model's attempts differ in method and in reward, and a reward can select between methods.
- **A short run shows the common lesson, not the lineage.** Forty steps were enough for every lineage to learn to write valid programs for the families it saw, and that is all that shows in the scores. The differences in method between lineages were small and growing.
- **Whether those differences grow into something worth harvesting is a question about the long horizon**, and it needs more families: five training families let a lineage learn each one's valid construction and nothing more general, and three unseen families are too few to harvest on. The long-horizon run is designed for this ([design/protocol.md](../design/protocol.md)).

## Caveats

- Eight families, all heuristic optimisation; 64 problems.
- One base model in the training pilot, one learning rate, eight lineages.
- Early in the pilot, programs could import libraries outside the three the statement allows and were paid for it; five of the first thousand attempts did. This was closed after a few steps, and no evaluated program uses one.
- Method differences are judged by a model and checked by readers on a sample; the mechanical reading agrees with readers on 92% of programs and leaves 2% unread.

## Where the evidence is

The logbook for 29 November holds all figures, the reader checks and the audit of the scorers.
