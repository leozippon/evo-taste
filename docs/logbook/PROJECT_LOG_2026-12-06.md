# Project log, 6 December 2026

## Pre-flight review of the engine

An independent review of the refactored engine (`docs/dev/audits/ENGINE_REVIEW_2026-12-05.md`) reported shortly after the long run had started. Verdict: fit for a five-day run; nothing on the normal path stops the run, corrupts its records silently or biases the ranking. Checked and found sound: resume and its commit point, kept adapters being the probed weights, the failure rule, where seeds come from (independent of which worker a member is in), the whole reward path, every blind refusal tried, the ranking, the manifest and the bootstrap pairing.

Findings, all fixed the same night and adopted by the running worker at checkpoint 0 (22:19, no step lost; none changes a result, so the scoring version stays 4):

- A kill during a failing member's last checkpoint could leave the whole worker unresumable: the committed checkpoint was deleted before its replacement was in place. The existing checkpoint is now kept and only the state is written.
- The supervisor's upgrade and hand-over never fired once a list held a failed or finished member, which would have blocked the move to more cards. It now waits only for members still on their course.
- A pathological program text could crash the host-side parser and loop the worker; it now reads as a program that does not parse and scores zero.
- The default checkpoint interval is every step.
- The harvest report's rank-correlation p is one-sided, as H3 is, and a sampled permutation p can no longer be zero.
- The blind receipt must be a row of the ledger; several stale comments and one false statement in the notes were corrected.

Kept on purpose and now said so in the engine notes: the two-card training path for the 27B in 8-bit form, which this run does not use, as the engine's second supported model for a larger-model run of the same protocol. Left as they are: two small duplications between the harness and the method comparison, which are not a small change to unify; a test holds the duplicated list equal.

The suite has 390 tests.

## The long run, first hours

- Steps 1 to 4 took 57, 49, 44 and 41 minutes with all 17 adapters in one worker on GPU 3. Training rewards are at the base model's level (about 0.3), as expected this early.
- Server memory is bounded: vLLM pins each loaded adapter version in host memory in a cache of 64; its resident memory rose to 15.9 GB at the 65th load and stayed flat; its card memory is constant at 26.3 GB.
- The worker's host memory rises: 5.5 GB at the start, 18.6 GB after four steps, lately by about 0.5 GB a step, with no accumulation found in the code. The workers are therefore restarted at a checkpoint every 40 steps (`logs/long-1/roll.sh`); a memory line is written every five minutes to `logs/long-1/server-memory.log`.

## Unattended operation

Two background processes, with every action logged to `logs/long-1/chain.log`:

- **Hand-over** (`scripts/hand_over.sh`): waits for the other session's release file `logs/long-1/cards-0-1-released`, then spreads the run over GPU 3 and each released card that has room, at the next checkpoint. A worker needs about 41.5 GB whatever its list. GPU 1 at present has only 37.7 GB free because of another user's job, so on present memory the hand-over makes two workers, on GPUs 3 and 0; three if GPU 1 has room at that moment.
- **After the last step** (`scripts/finish_run.sh`): evaluates the last adapters with the base model and the adapters kept at step 25 on the fixed problems, eight samples each, writes the run report, and runs the harvest ranking so that the manifest exists in the working tree. It stops there. Committing the manifest and opening the blind families are steps taken by hand.

The other session now expects to release GPUs 0 and 1 around the evening of 7 December, not the morning. At about an hour a step on one card the run will be near step 45 by then; with two workers after that, a step is expected to take under half an hour and less as answers shorten, which puts the last step around 10 to 11 December.
