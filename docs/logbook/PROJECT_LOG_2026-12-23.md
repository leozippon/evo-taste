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
