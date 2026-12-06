# Engine review, 5 December 2026

Independent review of the engine as it serves the long-horizon run (`docs/design/protocol.md`). Read at commit `3389991` (before the integration of the 24 families); findings were re-checked only where commits `b0dd7e5` to `73205f1` touch them. Line numbers are those of `4bdddae` where they were re-checked, else of `3389991`. Experiments ran on CPU with the test suite's tiny model and stand-in sampler; scripts are in `/tmp/engine-review-lzp/` on the compute machine.

## Verdict

Yes, fit to run five days unattended. Nothing found stops the run on its ordinary path, corrupts records silently, or biases the ranking. Two defects should be fixed in the code the run is using, and both fixes are small: a checkpoint rewrite in `Member.commit` that a kill can make unresumable, and the supervisor's handover that never happens for a list containing a failed member. Neither is likely in the first days, so both can be adopted at a later checkpoint with `upgrade-after`, as soon as finding A2 is fixed (A2 blocks exactly that mechanism once a member has failed). The test suite passed: 261 tests in 94 s, without the two family test files.

## Part A: survival and trustworthiness, by severity

### A1. A kill during a failing member's last commit leaves the worker unable to resume (defect, low probability, severe consequence)

`evotaste/member.py:406-407` (`commit`): `shutil.rmtree(final, ignore_errors=True)` and then `tmp.rename(final)`. In normal use `final` never exists when `commit` runs, because `restore` has already deleted every checkpoint after the committed step. The one exception is `fail()` after two faults at step s (`member.py` `step_failed` → `fail` → `commit`). With `--checkpoint-every 1`, which is what `logs/long-1/worker-args` uses, or at a probe step, checkpoint s is then the committed one. `commit` deletes it (about 0.8 GB, so the unlink is not instantaneous) before the new one is renamed into place, while `state.json` still says `active`, step s.

Reproduction (`/tmp/engine-review-lzp/kill_in_fail_commit.py`): member b faults twice at step 1, and the process is killed at the rename inside `fail()`. Every restart then raises `checkpoints/step_000001: optimizer.pt is missing` (`restore`, `member.py:233`). The worker, and every other member of the long run's single list, crash-loop until someone repairs the state by hand. The new restart cap in the supervisor bounds the loop, but it stops the whole run.

Consequence: low probability, since it needs a step fault twice in a row and a kill in a window of a fraction of a second. But it costs all 17 members until somebody intervenes.

Smallest fix: when `final` exists in `commit`, it is the committed checkpoint of this very step with identical weights, because a faulted update changes nothing. Keep it, and write only `state.json`: `if not final.exists(): write tmp, rename`. Then drop the stale comment "a redone step after a crash".

### A2. Supervisor handover and upgrade never happen for a list that holds a failed member (defect, operational)

`scripts/supervise_run.sh:67-76` (`min_ckpt`) takes the minimum `step` over all members of a list, failed ones included. A failed member's step is frozen at its failure, so `ck -gt seen_ckpt` never becomes true again. As a result, `upgrade-after` never stops that worker (it is waited on for ever, silently), and the new handover of a list that was removed from `lists` (lines 120-135) never stops the old worker. Its members stay `held`, so they are never started elsewhere.

The long run has one list of 17 members, so a single failure disables both mechanisms for the whole run. The protocol expects some failures ("most copies may stagnate, degrade or fail").

Smallest fix: in `min_ckpt` (and in the restart counter's step sum just above it, if it is meant to detect progress), skip members whose `status` is `done` or `failed`. With all members finished, the list is finished anyway.

### A3. Scorer crash on programs that Python's parser cannot hold (defect, very low probability)

`harness.defined_functions` (`harness.py:184`) and `harness.introspection` (`harness.py:288`) catch only `SyntaxError` and `ValueError` around `ast.parse`, and so do `method/phases.py:433` and `method/comparison.py:183`. `ast.parse` raises `MemoryError` ("Parser stack overflowed") from about 6,000 consecutive unary operators (6,000 characters, a few hundred tokens), and `RecursionError` from about 10,000 chained attributes, subscripts or binary operations.

Within 4,096 tokens only the first is reachable. If it were reached, `score_attempts` would raise in the worker, which would restart and regenerate nearly the same text at the same seed, crash-looping all members. The same program in the sandbox only crashes and scores 0, so the host side is the sole problem.

Smallest fix: add `MemoryError` and `RecursionError` to the four `except` clauses. The program then reads as unparseable, its run is a crash, and its reward is 0.

### A4. Default light-checkpoint interval loses up to 24 steps per kill (operational note, already handled for long-1)

`worker.py` `advance` makes `checkpoint_every` default to `probes.every` (25). A kill by a co-tenant would then cost up to 24 steps of every member of the worker, several hours. The long run sets `--checkpoint-every 1` in `logs/long-1/worker-args`, so a kill there costs at most the step in flight. That costs about 0.8 GB written per member per step, and the space used stays constant. Making 1 the default, or stating in ENGINE_NOTES that unattended runs set it, would remove the trap.

### A5. Things that are not defects but bound what the results mean (accepted limitations, stated for the record)

- The first fault of a step is held in memory only (`Member.fault`). A worker that dies between the first and the second fault gives the member a fresh first try. The failure rule can therefore under-fire across restarts, but it never fires spuriously. This is acceptable.
- Members of one worker are generated in one batch. vLLM's numerics depend on batch composition, so moving a member between workers or cards changes its samples only through that inherent nondeterminism (the docs say so). The seeds themselves are independent of placement.
- `rank_correlation` (`method/stats.py:122-136`) reports a two-sided permutation p, while H3 is one-sided ("not above zero"), and with more than 8 points it uses `mean(hits)` without the +1 correction, so p can be 0. Use `(1 + hits) / (1 + n)` and say which side is tested.

### Resources over five days (estimate for 17 members, 300 steps, probes every 25)

| Item | Size |
|---|---|
| Kept adapters | 13 probe steps × 264 MB × 17 ≈ 58 GB |
| Newest checkpoint's `optimizer.pt` | 17 × 0.53 GB ≈ 9 GB |
| A transient commit (`.tmp` beside the previous checkpoint) | up to about 0.8 GB more per member |
| Rollouts | 100–250 KB a step for an ordinary member, about 1 MB for the wide one: about 2 GB in all |
| Probes, history, problems | under 1 GB |
| Evaluation at 8 samples | tens of MB |
| Logs | vLLM's access log about a line per request; tens of MB per worker |

The total is about 70 GB against 674 GB free on `/Data2`, and nothing grows without bound. Each `worker run` start also writes an `uncommitted-<hash>.patch` (about 200 KB) when the tree is dirty.

Other resources:

- `/dev/shm`: each published version is 132 MB in bf16. Versions left by a killed worker are removed when the next worker of the run starts (`sampler.py:174-176`), unless the dead PID has been reused (a rare leak).
- File handles and memory: per-member locks, httpx clients closed after every generation, the sandboxes' pipes closed on discard, and a few bounded caches (`Run.prompt` at 4,096 entries, `problems.stream` at 2). Each member keeps about 0.8 GB of fp32 weights and optimizer state in CPU RAM, about 14 GB for 17 members.
- Disk full: every whole-file write is atomic, so a full disk ends the worker without corrupting anything; it leaves stray `.name.pid.tmp` files that are never read. History lines are appended, and a cut line is dropped on read.
- Orphans: the server and the sandboxes die with the worker (`PR_SET_PDEATHSIG`; `setpriv --pdeathsig`).
- Log rotation: there is none, and none is needed at these sizes.

## Part B: whether the code is what the owner asked for

### Debt (worth cleaning now, cheaply)

- B1. The two-card and FP8 training path serves no part of the experiment: `evotaste/fp8.py` (126 lines), `tests/test_fp8.py` (179), `worker.step_overlapped` and the overlap branch of `advance`, `--sequential`, `placement` for two cards, `tests/test_overlap.py`, the two-card cases in `test_worker.py` and `test_failure.py`, `Policy`'s `allocator` and device-index handling, and the profile keys `loader`, `cards`, `allocator`, `adapter_prefix` and `packed_rows` as far as they exist only for training the 27B. The 27B is used here only as the judge, which needs its server settings and path, not a trainer. If training the 27B is not planned, removing this path takes out roughly 600 lines and a layer of the worker's control flow. If it is kept on purpose, say so in ENGINE_NOTES, since that contradicts "exactly one experiment".
- B2. `open_tasks.unseal` (`open_tasks/__init__.py:54-60`) accepts any non-empty `Receipt`: `unseal(Receipt("anything"))` unsealed the process in a direct trial. The "receipt" suggests a verification that does not exist, and a forged `Receipt` is not refused, whatever OPEN_TASKS_NOTES says. Either check that `receipt.line` is in the ledger, which is a one-line change, or call it what it is: a process flag set by `harvest.blind` after the guard.
- B3. `member.py:406` carries the comment "a redone step after a crash", which is stale because `restore` already removes newer checkpoints (see A1).
- B4. `run_report.deviations` (`method/run_report.py:54-57`) says "a step redone after a restart: its last record", but `restore` filters history, so duplicates cannot occur. It also reads uncommitted history lines of a live run, against the module docstring's claim that history is "read as committed".
- B5. `stop_worker`'s comment in `supervise_run.sh` ("the worker defers SIGTERM while its server starts") describes no code: `cli._stop` exits at once, and the delay is only that of a blocking C call.
- B6. `harvest.blind_guard` uses `git diff --quiet HEAD -- path`, which compares the working tree with HEAD. ENGINE_NOTES says it also checks the index. The check is sound, because the file read is the working tree's, but the doc claim is wrong.
- B7. `worker.adopt` writes `prepared.json` before `config.yaml`. A kill between the two leaves a scoring version recorded with the old profile, and a second `adopt` then records the profile change as a separate entry. The harm is small. Write both, or note it.
- B8. `harvest.text` formats `blind_without_flagged` and `selection_without_flagged` with `:.3f`, which raises `TypeError` if every attempt of a label is flagged (`None`). It is unlikely, but it would make the report fail at the end of the run.

### Taste (optional)

- `harvest.Scores` and `method/report.Index` are two implementations of per-problem means with the bootstrap within families; one helper in `method/stats.py` could serve both. `report._fig` is a pass-through around `stats.fig`.
- `comparison.STATED` repeats the harness's library list (`_STATED`, inside the sandbox string), and `comparison.foreign_imports` repeats the shape of `harness.introspection`'s AST walk.
- `method/run_report.main` does not go through `cli.setup_logging` and `logged`, unlike every other command, which ENGINE_NOTES says all log their end.
- `tests/test_failure.py::test_the_supervisor_counts_a_failed_member_as_finished` extracts a bash function from the script by string index, which breaks with any reordering of the script. `tests/test_config.py:95` uses "Qwen/Qwen3-1.7B" as its example of a model without a profile; any name would do.
- `trainer.Policy.new_member(b_std=…)` exists only for tests and benchmarks.

## Checked and found sound

- Resume (read, and covered by tests that kill at every generation): `state.json` is the commit point and is written atomically after the checkpoint directory is renamed into place. Restore deletes history, rollouts, probes and checkpoints after the committed step and any `.tmp`. AdamW state is restored exactly, and a lost `optimizer.pt` is refused. The adapter kept at a probe step is the very weights the probe sampled with: the version is published from `self.weights`, and `commit` saves the same weights.
- The failure rule: half the base model's training probe score at the current probe and the previous committed one, consistent across restarts because the probes live in `state.json`. Two faults in a row leave the member exactly as before (the private optimizer copy, and the non-finite check before `opt.step`, both tested). A failed member is never restarted, by the worker or by the supervisor.
- Seeds: the LoRA initialisation comes from `torch.Generator(seed)` over sorted parameter names. Rollouts use `stable_seed("rollout", member seed, t, j) + k`, probes `stable_seed("probe", member seed, step, i)` (the base model's `("probe", "base", i)`), and evaluation `stable_seed("eval", adapter hash or "base", problem id) + k`. Problems come from `(run seed, t, j)` and `fixed_seed` only. No global random state is used on the run's path, and nothing depends on worker composition but vLLM's numerics.
- The reward path: a program is extracted only from an answer that stopped, and the rest are cut off with reward 0. The prompt holds only the statement (no anchors or references), and the payload holds only the arguments and the declared hidden keys. Late, crashed, invalid and nondeterministic runs score 0, and an undecided run is never scored (the worker ends). The score map is finite: a NaN gap gives `FLOOR` and a negative gap 1. The length rule and the advantage `(return − mean)/0.5` are finite, with exactly 0 when all returns are equal, and the loss is normalised by active tokens with non-finite checks. A fuzz of the 8 registered families' `value` with 4,800 malformed JSON answers raised nothing but `Invalid` (`/tmp/engine-review-lzp/fuzz_value.py`). The 16 newer families were not fuzzed.
- The blind line, tried directly: `family`, `module`, `families("blind")`, `problems.fixed_jobs` and `score_attempts` all refuse every blind family. `evaluate run --tag blind` is refused, and the comparison refuses the blind tag. No production module imports a family module except through the registry. The guard's refusals are tested one by one: missing, uncommitted, staged-only and modified manifests, wrong run or scoring version, a missing or changed adapter, no ledger table, no blind family. The vLLM logs hold no prompts or completions, only access lines, so ordinary commands' logs cannot carry blind content.
- Selection: ranking on selection-family means only, with ties broken by id. Baselines are listed and never ranked. Failed members take part with their last kept adapter (`population@S`). The early harvest follows the same rule at `probes.every`, and the harvest checks the hash of each evaluated adapter against the disk. The report's bootstrap resamples problems within families with one weight matrix, so every difference is paired. The median member is recomputed in every draw. The best of four uses the exact weights C(n−r, 3)/C(n, 4) in rank order, within strata too.
- Sandbox: CPU-time verdicts, starvation retries, pool size 8 per process, and teardown on the death of its thread or process.

## Not done

- Part B was read in full for the engine and harvest modules. `method/phases.py`, `selftest.py`, `fp8.py` and most tests were only skimmed, and none of the 16 newer family modules was read (separate audit).
- The changes in `b0dd7e5`..`73205f1` (24 families, the stream built in blocks, the restart cap and handover, H4 in the report, the probe's choice of fixed settings) were not reviewed, except where they touch A1 and A2.
- The question of the unfinished experiment: does a list with a failed member ever reach the upgrade or handover condition in `supervise_run.sh`? From the code, no (A2). It was not run.
- vLLM's memory behaviour over thousands of adapter loads and unloads in one server (about 5,100 for long-1) is untested; earlier pilots ran 40 steps at most. Watch the server's RSS and the card's memory in the first day.
