# Project log, 9 December 2026

## The long run, morning of the fourth day

`long-1` is at step 256 of 300 at 08:27, with all 17 adapters still in one worker on GPU 3. No member has failed, the supervisor has restarted nothing on its own, and the six scheduled restarts at a checkpoint (every 40 steps, for the worker's host memory) each lost nothing. A step now takes about 14 minutes, against about an hour at the start, because answers have shortened. The last step is expected this evening; the chain that follows evaluates the last adapters and those kept at step 25, writes the run report and the harvest ranking, and stops before the manifest is committed.

The move to more cards never happened. The other session reported today that it was interrupted on 6 December, never used GPUs 0 and 1 and never sent the release signal; those cards have since been taken by other users. The hand-over watcher was stopped; the run finishes on GPU 3. The other session takes GPUs 5 and 6, which this project does not need.

A first look at training rewards (means over ten steps; these are rewards on the training stream, not probes or evaluations):

| | Steps 1–10 | Steps 121–130 | Steps 247–256 |
|---|---|---|---|
| Members at 2.5e-5 (eight) | 0.31 to 0.33 | 0.43 to 0.51 | 0.49 to 0.59 |
| Members at 5e-5 (eight) | 0.31 to 0.34 | 0.43 to 0.49 | 0.38 to 0.54 |
| Wide baseline | 0.33 | 0.57 | 0.61 |

- Every member learned for the first hundred steps or so. After that the members at the lower rate kept rising, while at the higher rate several levelled off and two fell back (m07 from 0.44 to 0.38, m13 from 0.49 to 0.44), with fewer valid programs (0.80 and 0.75 of attempts against 0.9 and more elsewhere).
- Deviation from the base model at step 256: 0.23 to 0.39 nats per token at the lower rate, 0.43 to 0.66 at the higher one.
- The spread between members has grown from 0.03 at the start to 0.2.

Nothing is concluded from this: the harvest is decided on selection families, which the training reward does not show.
