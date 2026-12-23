# Project log, 23 December 2026

## The gate read on the 27B

The usability gate on Zenith finished at 02:06 UTC: 960 episodes of the untrained 27B in two jobs, on the same fixed problems as the 4B gate (the two reports carry the same hash of the problems). It took 13 jobs, of which the platform stopped 11, most within minutes. The report is `docs/gate/usability-gate.yaml`.

- **Every family passes.** All eighteen new families and all twelve older selection families meet the four thresholds on the 27B. On the 4B eleven and eight do.
- **Three new families pass narrowly.** In graph-drawing 72% of episodes end at the given program and 88% of turns give no valid result. Sequence-alignment stands at 72% and 70%, circle-packing at 69% and 52%. The threshold for ending at the given program is 75%.
- **What a draw would give.** On the 27B's gate twelve blind and six new selection families, so eighteen selection families in all. On the 4B's gate seven blind and four, twelve in all. Eleven new and eight older families pass on both models.
- **The two models on the same problems.** The median family ends at the given program in 9% of the 27B's episodes against 31% of the 4B's. Its scores across episodes spread twice as wide (0.16 against 0.09), and half as many of its revisions leave the score unchanged (28% against 56%). The 27B has more turns without a valid result, 44% against 21% in the median family and more in 23 of the 30 families. So the environment tells the 27B's episodes apart far better than the 4B's, and the 27B has more to gain from programs that run and finish in time.

No draw is made before the check-in, because the gate that counts is the one of the model the long run uses.
