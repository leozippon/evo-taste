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

## The probes up to step 250

The run report on the eleven probes so far (`results/long-1/run-report-early.txt` on the compute side; one attempt per member at 48 training-family and 24 selection-family problems per probe, so single figures are coarse).

Scores, as means over the members of a stratum with the range in brackets; the base model's probe gives 0.289 on training families and 0.268 on selection families:

| Step | Training families, 2.5e-5 | Training families, 5e-5 | Wide | Selection families, 2.5e-5 | Selection families, 5e-5 | Wide |
|---|---|---|---|---|---|---|
| 0 | 0.34 (0.31 to 0.39) | 0.30 (0.26 to 0.35) | 0.28 | 0.22 (0.18 to 0.26) | 0.26 (0.19 to 0.29) | 0.24 |
| 50 | 0.40 (0.33 to 0.45) | 0.39 (0.32 to 0.45) | 0.47 | 0.27 (0.22 to 0.35) | 0.26 (0.14 to 0.31) | 0.31 |
| 100 | 0.46 (0.40 to 0.52) | 0.45 (0.41 to 0.49) | 0.56 | 0.30 (0.26 to 0.36) | 0.27 (0.19 to 0.33) | 0.30 |
| 150 | 0.49 (0.46 to 0.51) | 0.46 (0.40 to 0.49) | 0.56 | 0.29 (0.23 to 0.35) | 0.26 (0.21 to 0.34) | 0.25 |
| 200 | 0.51 (0.47 to 0.55) | 0.47 (0.40 to 0.55) | 0.56 | 0.27 (0.18 to 0.34) | 0.27 (0.20 to 0.34) | 0.31 |
| 250 | 0.53 (0.48 to 0.57) | 0.47 (0.38 to 0.53) | 0.58 | 0.28 (0.20 to 0.32) | 0.25 (0.13 to 0.30) | 0.30 |

- On the families trained on, every member rises and the lower rate keeps rising to the end, while the higher rate is flat from about step 125. The share of valid programs goes from 0.56 for the base model to 0.90 and 0.86, and answers shorten from about 1,650 tokens to about 490 and 790.
- On the selection families the mean of the members does not move away from the base model's at any step. Individual members range from 0.13 to 0.32 at step 250; how much of that is the member and how much the single attempt, the evaluation with eight samples will show.

The lineages' share of the variation in method, within problems, among valid programs (the first hypothesis; figures marked * have p ≤ 0.01 against member labels shuffled within problems):

| Step | Has an improvement phase, training families | Selection families | Has a working phase, training families | Selection families |
|---|---|---|---|---|
| 0 | 0.00 | 0.03 | 0.00 | 0.06 |
| 25 | 0.04* | 0.11* | 0.01 | 0.11* |
| 50 | 0.10* | 0.15* | 0.08* | 0.09* |
| 100 | 0.13* | 0.19* | 0.13* | 0.20* |
| 150 | 0.17* | 0.26* | 0.09* | 0.20* |
| 200 | 0.17* | 0.23* | 0.15* | 0.29* |
| 250 | 0.19* | 0.29* | 0.15* | 0.19* |

- The members start indistinguishable in method and become distinguishable gradually: on the training families the share rises over the first 150 steps and then holds; on the selection families, which no member trains on, it is larger, between 0.19 and 0.41 from step 100 on. Both learning-rate strata show it separately.
- The habit itself spreads: among valid programs on selection families the share with an improvement phase goes from 0.28 at the start to 0.42 at step 250.
- So a member's way of working does become its own and carries to families it never saw, while its score on those families does not rise on average. Whether the lineages that differ in method differ in score there, and whether the best of them hold up on the blind families, is what the harvest decides.

The method comparison by the judge is prepared (`configs/comparison/long-1.yaml`, written before either evaluation existed): every member at step 25 and at step 300 against the base model, against itself and against 30 pairs of other members.

One of the owner's other sessions asked whether two folders on another instance's storage were this project's; they are not, and it was told so.
