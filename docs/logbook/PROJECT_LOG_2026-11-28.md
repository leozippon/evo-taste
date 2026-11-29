# Project log, 28 November 2026

## The anchoring test: reversed taste-shaped reward on nine lineages

The reversed taste-shaped reward (among a member's correct answers, the least characteristic earn most) had come out 1.2 and 1.8 points above plain training in the two lineages of pilot E. Seven more lineages were trained to test it: the step-45 members `placebo-adv`, `ground_up-adv`, `small_case-adv`, `observe-adv`, `verify-adv`, `procedure-adv` cloned into the reversed rule (their plain clones already existed from pilot F), and `unseeded-b-adv` cloned into both the plain and the reversed rule. All ran 45 further steps. Evaluation tag `r90`: 1,861 selection items (one per procedural family, 80 per real-data source), two samples; the comparison uses the 1,840 items every clone answered.

Reversed against plain, same parent, nine parents (interval over parents and items; p from the exact sign-flip test over parents):

| Measure | Difference | Interval | Parents agreeing | p |
|---|---|---|---|---|
| Accuracy, all items | −0.6 | −2.2 to +0.8 | 5 of 9 | 0.38 |
| Held-out items of training sources | −0.5 | −3.0 to +1.8 | 4 of 9 | 0.66 |
| Unseen sources | −0.7 | −2.0 to +0.9 | 6 of 9 | 0.32 |
| Problems the base model never solved | −3.4 | −5.2 to −1.7 | 9 of 9 | 0.004 |
| Problems the base model solves sometimes | −1.2 | −4.0 to +1.2 | 5 of 9 | 0.28 |
| Problems the base model has mastered | +2.2 | +0.6 to +4.0 | 8 of 9 | 0.027 |
| Math | −2.7 | −4.4 to −0.7 | 8 of 9 | 0.008 |
| Code | +0.2 | −3.2 to +3.2 | 5 of 9 | 0.92 |
| Logic | +0.1 | −1.7 to +2.0 | 5 of 9 | 0.96 |
| Answer length, tokens | −292 | −388 to −187 | 8 of 9 | 0.008 |
| Answers cut off, points | −0.9 | −1.3 to −0.5 | 8 of 9 | 0.008 |
| Deviation from base, nats per token | −0.133 | −0.172 to −0.098 | 9 of 9 | 0.004 |

Per parent, accuracy difference and change in deviation: relations +1.3 (−0.221), unseeded +1.9 (−0.175), unseeded-b +0.6 (−0.218), verify +2.0 (−0.125), observe −1.0 (−0.121), ground_up −2.4 (−0.106), small_case −2.3 (−0.093), procedure −2.6 (−0.078), placebo −3.4 (−0.062). The four parents that gained are the four in which the rule removed the most deviation; rank correlation between change in deviation and change in accuracy −0.83 (permutation p 0.008). The two unseeded parents gain 1.3 on average, the seven distilled ones lose 1.2.

For comparison, the forward rule against plain in its two lineages: accuracy −9.5 (−5.1 and −13.9), deviation +0.89.

Reading:

- The gain reported on 27 November from two lineages does not hold. Over nine lineages the reversed rule changes nothing on balance.
- It is a trade. It keeps mastered problems, shortens answers and removes truncation; it learns less of the frontier in every lineage, and loses on math.
- The frontier cost is close to mechanical. A correct answer to a problem the base model never solves is an answer the base model finds improbable, so a rule that pays least for a member's least base-like correct answers pays least for its discoveries.
- This qualifies the earlier statement that distance from the base model is only a cost. Across members under plain training, deviation did not correlate with frontier gain; but removing deviation by intervention removes frontier gain. Movement away from the base model is how a member learns what the base model could not do, and also how it loses what the base model could. What neither direction of the rule does is separate the two.
- Anchoring is useful as a repair: where a lineage had drifted far (the unseeded ones, `relations`), pulling it back paid.

The findings page, the summary and the amplification design were corrected accordingly.

## Larger base model: start of the stage

The user's direction of 27 November (a larger base model, up to Qwen3.8-27B) is taken up as a separate stage, designed in `docs/design/scale.md`. The order of questions puts first the one that needs no training and decides whether the rest is worth its cost: whether the larger model's own correct answers to one problem differ in method, where the 1.7B's did not. The build spec is `docs/dev/SCALE_SPEC.md` (work package WP-M, the method census).

Running in parallel since 01:00:

- A feasibility scout: models available in trainable form, layouts on 46 GB cards, measured sampling and training speed, and sampler/trainer agreement. Its downloads (float weights of the 27B and the 14B) were interrupted by a session restart and resumed. Because GPUs 1 and 5 are lent to the owner's other session until about 30 November, the scout was also asked whether one 27B worker fits on two cards with the weights kept in 8 bits on both sides.
- A developer building the method census, without GPU use until the scout's measurements are done.
- A developer closing the known verifier loophole (an unevaluated arithmetic expression credited as its value), now that no run is in progress. This bumps the rules version, so the finished 1.7B pilots stop being evaluable under the current code; their records stay.

The user did not answer the question of whether to ask the other session for GPUs 1 and 5 back and said to continue. The default taken: work on GPUs 2 and 7 until that session's arm ends, and ask it first if a run needs more.

Coordination with the other session (02:00): one of its nightly fits fell back to GPU 7 at 01:33 while the card was briefly empty and a scout measurement failed to start. At my request its fits now stay on GPUs 3 and 4. It reported that its first arm has ended, that GPUs 0 and 6 will be free after about half a day of scoring, and that GPUs 1 and 5 stay with its second arm until the afternoon of 29 November.

## Verifier: the expression loophole and three parsing defects closed

Rules version `2026-11-28.literal-forms` (details and measurements in `docs/dev/VERIFY_NOTES.md`).

- **Unevaluated expressions.** When the reference is a number in final form (integer, decimal, fraction of two integers, mixed number, scientific notation), an answer that is not a number in final form is no longer credited. A decimal reference still accepts an exact irrational form (`\pi` for 3.14). Re-judging every stored math record: 29 of 45,334 credited census answers lose credit and 4 of 12,586 in the pilot F evaluation; all 33 were read and all are unevaluated (`389 \cdot 463`, `8!`, `\binom{16}{7}`, `2^{18}`); nothing gains credit. About 1,500 credited answers containing an operator keep credit because their reference is itself an expression.
- **Three parsing defects found on the way**: clock times read as ratios (any `h:00` credited for `6:00`), statement-label lists such as `(2)(3)` read arithmetically, and thin-space thousands read as zero. Fixed; no stored verdict changes.
- **Consequences.** The eight Round 2 run directories made under the old rules are refused by the current code for training, resumption and new evaluation tags; their records remain readable. Census outputs now record the rules version and a census made under another version cannot be resumed; the 1.7B strata table stays readable (9 of 27,612 rows would change stratum). The suites file keeps its part assignment; only the rules line changed, and two references that used to fail their own check joined the train part.
- A full regeneration of the suites differs in nine code references whose own check depends on machine state (eight library-documentation and LeetCode items pass now, one that asserts a timing fails). The committed assignment was kept; the build is therefore not exactly reproducible on another machine state, which is recorded as a limitation.

## Scale scout: what a larger model costs

Full notes: `docs/dev/SCALE_SCOUT.md`. All measurements on single 46 GB cards with the engine's prompts, thinking disabled, rank-32 adapters.

Qwen3.8-27B is not a larger copy of the 1.7B: it is a hybrid of 48 linear-attention (Gated DeltaNet) layers and 16 full-attention layers. Consequences for the engine: five more projection names for the adapter (234M adapter parameters), no packed shared-prefix rows in the trainer, renamed adapter keys for the server, and a server whose concurrency is limited by a per-sequence recurrent state (about 52 MB), not by attention tokens.

| Model | Sampling, tokens/s | Training, tokens/s | Layout | Probe accuracy (item mean) | Mean answer, tokens |
|---|---|---|---|---|---|
| Qwen3-1.7B | 4,923 | 2,311 | one card | 0.52 | 511 |
| Qwen3-4B-Instruct-2507 | 2,093 | 1,162 | one card | 0.75 | 1,088 |
| Qwen3-14B | 1,264 | 563 | one card each | 0.69 | 558 |
| Qwen3.8-27B, 8-bit weights | 607 | 203 | one card each | 0.78 | 1,134 |

- **The 27B trains on two cards.** The official 8-bit weights are served by the sampler on one card and held by the trainer on the other, kept in 8 bits and expanded layer by layer at use. Sampler and trainer log-probabilities agree to 0.009 per token and 0.0010 per token summed, as closely as the 1.7B pair (0.0115 and 0.0013). In 16-bit form the weights alone exceed a card, and one worker would need four.
- **Cost of a member-step on the 27B**: about 4 minutes of sampling and 5 of training with 24 problems × 4 attempts; about 7 and 10.5 with 48 × 4. Answers that run to the token limit set a floor of about 4 minutes. The trainer is slow partly because the linear-attention recurrence runs in a pure-torch fallback; faster kernels exist and were not installed.
- **Accuracy with thinking disabled does not rise much with size on our probe set**: the 4B instruct model is close to the 27B, and the 14B is below both. The 27B writes answers twice as long as the 1.7B, and 8% reach the token limit.
- **The 1.7B's difficulty strata do not carry over**: larger models solve about 60% of the problems the 1.7B never solved. Each model needs its own census.

Decisions:

- The 27B in 8-bit form is the model of this stage, with one worker per two cards. With four cards that is two workers, about 290 member-steps a day at 24 × 4.
- The 4B instruct model is added to the method census as a third size, because it would run the same pilots at a quarter of the cost with no engine change if the answer to the first question does not depend on going all the way to 27B.
- The 14B is dropped: slower than the 4B and less accurate with thinking disabled.

## Method census: build, smoke run and a reader's check

The method census (`docs/dev/SCALE_SPEC.md`, WP-M; operator notes in `docs/dev/SCALE_NOTES.md`) was built and run on 60 items as a smoke test, then started in full as run `method-2`: 1,800 train items (math 900, code 600, logic 300, stratified by the 1.7B's census stratum), three subject models (Qwen3-1.7B, Qwen3-4B-Instruct-2507, Qwen3.8-27B in 8-bit form), 8 attempts per item, 2 requested alternatives per item with a correct attempt, the 27B as judge without thinking. Two unattended chains run it on GPUs 7 and 2; expected to finish in the evening.

Smoke run, 60 items, first version of the judge definitions (indicative only):

- Spontaneous pairs of correct attempts are almost always judged the same method: judged different in 7% of pairs for the 1.7B and 3% for the 27B.
- Asked for a different method, the 1.7B is correct but repeats its method (correct and judged different on 5% of items); the 27B is correct and judged different on 31% (67% for code).
- Correct attempts are more typical than wrong ones for the 1.7B (standardised difference in mean token log-probability 0.63); for the 27B the difference is not distinguishable from zero on 60 items.
- Judge with and without thinking agree on 92% of pairs (kappa 0.76); verdicts on swapped repeats are consistent in 96% without thinking and 94% with. Thinking costs 2.2 times the time. The judge runs without thinking.

A reader then read all 102 alternatives the 27B produced in the smoke run (51 items), with the problem and the solution shown:

| Domain | Correct alternatives | Same method | Variant | Different |
|---|---|---|---|---|
| Math | 53 | 31 | 15 | 7 |
| Code | 22 | 2 | 9 | 11 |
| Logic | 16 | 14 | 2 | 0 |
| All | 91 | 47 | 26 | 18 |

- By the reader's labels one correct alternative in five is a different method, half of them in code; 11 of 51 items have one. The different ones are other standard techniques of comparable quality (15) or cruder ones such as simulation in place of an invariant (3).
- The judge agrees with the reader on 32 of 49 pairs (kappa 0.48), and in 16 of 17 disagreements the judge is one step further from "same". The first definitions over-called difference; they were revised before the full run (a loop against recursion for one algorithm is a variant; going through the options after deriving an answer is checking), and the full run's verdicts will be checked against readers on 160 pairs.
- Four alternatives in five announce that they are alternatives or refer to the solution shown ("To satisfy the requirement for a genuinely different method, I will use…"); 3 of 91 are both different and readable as an ordinary answer. They are also longer than attempts (mean 1,367 against 1,099 tokens). Used as they are, they are not training targets.
- The 1.7B's alternatives are the same solution again: 14 of 22 code alternatives repeat the shown program with only comments changed.
- About 4% of answers scored correct do not derive their answer (a guess among the options after a failed computation). The judge now flags this per solution, and method figures are computed on pairs where both solutions derive.
- A leniency of the verifier noticed on the way and left as it is: against an exact decimal reference, a decimal answer needs six significant digits, so 306,956.02 is credited for 306,956.63.

Two measurements were added to the full run after the smoke: per-solution derive flags in the judge, and a rescue stage (`evotaste/rescues.py`): on problems where a model's own attempt failed, the model is shown that attempt and asked either for a different method or simply to try again, and both are compared with a plain fresh attempt. The first census asks whether other methods exist; this one asks whether they solve what the default method does not.

If the full run confirms the smoke, the single method per problem is not a property of the small model: a model sixteen times larger also reuses one method spontaneously, and what size adds is a limited ability to produce another when asked, mostly in code.

## The engine on the 27B: accepted

The engine now runs on Qwen3.8-27B (`docs/dev/SCALE_SPEC.md`, WP-S; operation in `docs/dev/SCALE_NOTES.md`). What changed:

- **Model profiles** (`configs/models.yaml`): everything that depends on the base model is one entry, frozen into a run when it is prepared. Profiles exist for the 1.7B (its previous settings), the 4B instruct model and the 27B.
- **Trainer on 8-bit weights**: the 27B's frozen weights stay in 8-bit storage on the trainer's card and are expanded layer by layer at use. Faster kernels for the linear-attention layers were installed (update 1.39 times faster, agreement unchanged).
- **Two cards per worker**, sampler on one and trainer on the other, with one member's sampling overlapping another member's update. Measured: 7.3 member-steps per hour per pair without the overlap, about 10 with it (a member-step of 24 × 4 every 6 minutes). The pair is limited by generation: 300 to 380 s for 96 answers, against 100 to 280 s for the update.
- **Consistency limits per model**, set from measurement. On the 27B a served base model in place of a member's adapter is caught once the member has moved about 0.003 nats per token (about three updates).
- **Per-update deviation** from the base model is recorded for every member at every step.
- The 1.7B is unchanged: on identical inputs the old and new trainer give bit-identical adapters and log-probabilities; whole runs differ only as two runs of the same code do, because the sampler is not reproducible.
- Server cache budget on the 27B is 8G: at 9G the server ran out of memory during a probe beside another user's 2.7 GB process.

Acceptance run (`wps-accept27`, GPUs 1 and 5, handed back by the other session at 11:55): unseeded members, a distilled one, a taste-shaped clone added to a running run, a kill before a checkpoint and a resume, the swap check, an evaluation in two shards and a deviation pass all behaved as specified.

Learning rate. Deviation from the base model after updates 1 to 5, same prompts for all:

| Updates | 27B at 1e-4 | 27B at 3e-4 | 1.7B at 1e-4 |
|---|---|---|---|
| 1 | 0.0005 | 0.0054 | 0.0015 |
| 2 | 0.0012 | 0.016 | 0.0094 |
| 3 | 0.0032 | 0.027 | 0.021 |
| 4 | 0.0036 | 0.044 | 0.028 |
| 5 | 0.0044 | 0.070 | 0.031 |

At 1e-4 the 27B moves about seven times less per update than the 1.7B. At 3e-4 it matches the 1.7B for three updates and then keeps growing by about 1.6 times per update where the 1.7B levels off; batch accuracy stays in the base model's range over six updates. Pilot G uses 3e-4, and its per-update deviation is watched for acceleration.

Other observations from the acceptance run:

- Length is the first thing training changes on the 27B. On the fixed probe set the 3e-4 member's answers went from 1,091 to 838 tokens and from 7.3% to 3.4% cut off within six updates. In training batches, math answers average 1,750 to 2,140 tokens and up to 30% of them are cut off; 15 to 25% of answers pass the free 2,048 tokens.
- For the taste-shaped reward, scoring answers under member and base model costs 134 to 156 s per step. Just after cloning from a barely trained parent, the characteristic score varies within a problem by only 0.002 to 0.003 nats per token (0.03 to 0.04 on the 1.7B at step 45), so the reward amplifies a very small signal until the member has moved.

## The 27B's own strata, and typicality

From the method census's 27B attempts (1,800 train items, 8 attempts each):

| Domain | Never solved | Solved sometimes | Mastered | Accuracy | Cut off at 4,096 tokens |
|---|---|---|---|---|---|
| Math | 212 | 154 | 534 | 0.66 | 22% |
| Code | 18 | 156 | 426 | 0.83 | 5% |
| Logic | 38 | 54 | 208 | 0.77 | 5% |

- Of the 268 items never solved, 136 have at least six of eight attempts cut off at the token limit. With thinking disabled the 27B deliberates in the open on hard math problems ("Wait, looking closely…", "Let's reconsider"), without looping, and runs out of room. A large part of what is hard for the 27B in this environment is finishing.
- Preliminary, on the data available at 14:15: correct attempts are more typical of the model than wrong ones at both sizes. Within problems with mixed outcomes, the standardised difference in mean token log-probability is 0.25 for the 1.7B and 0.52 for the 27B (0.27 with cut-off answers excluded). Accuracy rises from the least to the most typical third of a problem's attempts from 0.41 to 0.50 for the 1.7B and from 0.53 to 0.70 for the 27B. The relation that made distance from the base model costly on the small model is at least as strong on the large one.

## Pilot G started

Design: `docs/dev/SCALE_SPEC.md`, WP-G; config `configs/run/pilot-g.yaml`. Four unseeded 27B lineages `g1`–`g4` under the centred rule, 24 problems × 4 attempts, learning rate 3e-4, to step 12; then each is cloned into plain training and the taste-shaped reward toward its own direction, to step 24.

- Strata table from the method census (`results/census/method-2-27b/strata.tsv`, SHA-256 `ba5d559e…2444`). The engine's fixed domain mix does not fit these strata, so a run can now set shares by stratum with domains as available: per step 13 to 14 sweet problems, 4 to 5 never solved, 6 mastered; over 24 steps 317 sweet (math 134, code 136, logic 47), 115 never solved, 144 mastered; no item twice.
- Phase 1 (the four parents) started at 18:02 on GPUs 1 and 5 under the supervisor; expected to reach step 12, with probes, between 01:00 and 02:00 on 29 November. Phase 2 (eight clones) follows on two pairs when GPUs 2 and 7 are free.

## Method census: results

Run `method-2` finished at 22:14 (report: `results/method/method-2/analysis/report.txt`). 1,800 train items, 8 attempts per item and model, 14,400 attempts per model; 13,934 judged pairs, none unparsed; intervals are item bootstraps. Figures below count pairs in which the judge found that both solutions derive their answer. Reader checks of the judge are in progress and are reported below when they arrive.

Accuracy of the three models on the 1,800 items: 1.7B 0.39, 4B 0.67, 27B 0.73 (math 0.66, code 0.82, logic 0.77). Cut off at the token limit: 1.7B 0.7%, 4B 14%, 27B 14% (math 22 to 24% for both larger models). Mean answer length 674, 1,350 and 1,464 tokens.

**Spontaneous variation.** Share of pairs of one model's distinct correct attempts at one problem that use a different method:

| Model | All | Math | Code | Logic | Its own sweet-spot problems | Variant or different, all |
|---|---|---|---|---|---|---|
| 1.7B | 1.9% (1.2 to 2.8) | 1.7% | 2.8% | 0.4% | 2.8% | 9.6% |
| 4B | 1.8% (1.3 to 2.4) | 1.2% | 3.3% | 0.0% | 4.2% | 8.6% |
| 27B | 2.6% (1.9 to 3.3) | 0.9% | 5.4% | 0.4% | 5.3% | 11.7% |

On the problems where both the 1.7B and the 27B have a pair: 2.0% against 2.1%. A model sixteen times larger does not vary its method more than the small one. Only in code is there a visible rise (2.9% to 4.8% on matched problems; 8.8% on the 27B's own sweet-spot code problems).

**On request.** Shown one of its correct solutions and asked for a different method, share of problems on which an alternative is correct and judged a different method:

| Model | All | Math | Code | Logic | Alternative correct |
|---|---|---|---|---|---|
| 1.7B | 2.1% | 1.3% | 4.3% | 0.0% | 98% |
| 4B | 16.8% | 14.9% | 24.5% | 4.0% | 95% |
| 27B | 27.2% | 15.3% | 49.2% | 9.2% | 96% |

This is where size shows: the ability to produce another method when asked grows from almost nothing to about a quarter of problems, half of the code problems. (The reader check of the smoke run found the first judge definitions too generous here; the figures await the reader check of the revised ones.)

**Across models.** When two models both solve a problem, how often do their solutions use different methods: 1.7B against 27B 6.6% (math 3.9%, code 12.5%, logic 0.7%), 4B against 27B 4.8%, against about 2% within each model. Models of very different size solve a problem the same way more than nine times in ten.

**Guessing.** The judge finds that 9% of the 1.7B's solutions scored correct do not derive their answer (12% in math, 13% in logic: an option picked after a computation that matched none), against 1.4% for the 4B and 1.0% for the 27B. Counting such pairs, the 1.7B's spontaneous variation reads 6.3%, which is why the cleaned figure is used.

**Typicality.** Within problems with mixed outcomes, the standardised difference in mean token log-probability between a model's correct and wrong attempts is 0.22 for the 1.7B and 0.48 and 0.49 for the 4B and the 27B. For the larger models most of this is length: long answers are both less typical and less often right. After removing the within-problem effect of length it is 0.22, 0.14 and 0.11. Correct answers are the more typical ones at every size, weakly once length is set aside.

**Judge.** Verdicts on 200 swapped repeats agree in 93% (kappa 0.69), derive flags in 97%. On code, the judge's verdict tracks a mechanical distance between the constructs two programs use (Spearman 0.58; mean distance 0.10 for same, 0.39 for variant, 0.59 for different).

### Rescue, preliminary (1.7B and 27B complete, 4B running)

On problems where a model's own attempt failed (the attempt drawn before any outcome was seen), accuracy of a fresh plain attempt, of a retry after being shown the failed attempt, and of a different method after being shown it:

| Model | Items | Fresh attempt | Shown, try again | Shown, different method | Different − again |
|---|---|---|---|---|---|
| 1.7B | 600 | 0.164 | 0.048 | 0.083 | +0.035 (0.018 to 0.052) |
| 27B | 241 | 0.248 | 0.122 | 0.154 | +0.031 (−0.002 to 0.062) |

- Showing a model its own failed attempt, with the neutral remark that it may or may not be correct, makes it much worse than starting afresh: by 11.5 points for the 1.7B and 12.5 for the 27B. The model follows its failed attempt.
- Asking for a different method recovers about 3 points of that at both sizes (7 in code) and stays 8 to 9 points below a fresh attempt.
- On problems without a single success in the other seven attempts, a different method solves 6.5% (1.7B, 336 items) and 1.6% (27B, 127 items) at least once in two tries; trying again 3.3% and 0.8%.

So within this design a second method does not solve what the default method fails; the comparison is confounded by the harm of seeing the failed attempt, which the approaches census (no solution shown) avoids.

### Reading

- The premise that a larger model holds several ways of solving a problem among which a lineage could settle is not borne out for what a model does of its own accord. At 1.7B, 4B and 27B alike, two correct attempts at one problem use a different method about once in fifty, and two models sixteen-fold apart in size use the same method more than nine times in ten. In these task families the method belongs to the problem.
- What grows with size is latent: the 27B can produce another correct method on request for about a quarter of problems, and for half of the code problems. Training on one's own attempts never sees this variation, because the attempts do not contain it.
- This explains, without appeal to model size, why every amplification rule on the 1.7B amplified manner: manner is what varies between a model's attempts.

### Reader check of the judge

Five independent readers labelled the 160 pairs of the reader sample by hand (stratified by kind of pair, subject model, domain and judge verdict; 40 pairs labelled twice). Labels and per-pair notes: `results/method/method-2/reader-labels/`.

| Judge's verdict | Pairs | Readers: same | Variant | Different |
|---|---|---|---|---|
| Same | 55 | 55 | 0 | 0 |
| Variant | 53 | 27 | 23 | 3 |
| Different | 52 | 17 | 15 | 20 |

- Two readers agree with each other on 88% of the 40 doubly labelled pairs (kappa 0.77), and on 95% for different against not different.
- Judge and readers agree on 61% (kappa 0.42; code 0.61, math 0.39, logic 0.21). The disagreement runs one way: the judge never calls a difference the readers see "same", and calls "different" what readers confirm in 38% of cases (39% for spontaneous pairs, 36% for requested, 44% across models). Also with the revised definitions, the judge is generous.
- The readers' common observation: a solution that announces "a genuinely different method" usually carries out the same computation, re-presented; the judge takes the announcement at its word more often than a reader does.
- Derive flags: judge and readers agree on 306 of 320 solutions; the judge flags 10 that readers accept and misses 4.

The judge's figures above are therefore upper bounds. Weighting the judge's verdicts by how often readers confirm them (a different method in 39% of the judge's "different" and 5% of its "variant" for spontaneous pairs; 36% and 8% for requested pairs; small cells, so rough):

| | 1.7B | 4B | 27B |
|---|---|---|---|
| Spontaneous: two correct attempts use different methods | about 1% | about 1% | about 1.5% |
| On request: a correct alternative by a different method | about 1% | about 9% | about 13% |

The conclusions stand and sharpen: of its own accord a model reuses its method about 99 times in 100 at every size, and on request the 27B produces a really different correct method for something between an eighth (readers) and a quarter (judge) of problems.

### Rescue, final (all three models)

Report: `results/method/method-2/rescues/analysis/report.txt`.

| Model | Items | Fresh attempt | Shown, try again | Shown, different method | Again − fresh | Different − again |
|---|---|---|---|---|---|---|
| 1.7B | 600 | 0.164 | 0.048 | 0.083 | −0.116 (−0.137 to −0.096) | +0.035 (0.019 to 0.052) |
| 4B | 349 | 0.176 | 0.060 | 0.120 | −0.116 (−0.149 to −0.085) | +0.060 (0.029 to 0.093) |
| 27B | 241 | 0.246 | 0.122 | 0.149 | −0.124 (−0.159 to −0.086) | +0.027 (−0.004 to 0.058) |

The harm of being shown one's own failed attempt is the same 12 points at every size. A different method recovers part of it, most in code (+7, +14 and +5 points), and at no size and in no domain does it beat a fresh plain attempt by more than noise (code: +2, −1 and −12 points against fresh). On problems with no success among the other seven attempts, a different method solves 6.6%, 6.6% and 1.6% at least once in two tries.
