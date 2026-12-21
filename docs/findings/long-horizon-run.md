# The long-horizon run

This page reports `long-1`, the run registered in [design/protocol.md](../design/protocol.md): sixteen copies of a 4B model and one wide baseline, each trained for 300 steps on its own attempts at open tasks, with nothing pulling it back and no member rescued or replaced. It ran from 5 to 9 December 2026. The harvest ranking was committed on 19 December, and the six blind families were then opened once ([blind-ledger.md](../blind-ledger.md)).

The short answer has four parts.

- **Members do grow a way of working of their own, gradually, and it carries to problems they never trained on.** This is the first time the project sees it.
- **Picking the best member on unseen families works, modestly.** The harvested member beats the untrained model and the typical member on the blind families, and the long horizon is needed for that.
- **The way of working is not what makes the winner better.** A member's method tells nothing about its blind score that its training score does not.
- **One model given more attempts does not replace the population.** A single wide member matched the harvest in the run, but three replications of it did not. Across four seeds a wide member averages the untrained model's score on the blind families.

## The run

Every member attempted 12 freshly generated problems per step, one of each training family, four times each, and was updated once on those attempts. Eight members trained at a learning rate of 2.5e-5 and eight at 5e-5. The wide baseline made sixteen attempts per problem at 5e-5. No member failed under the registered rule.

At step 300, and at step 25 for the early harvest, every adapter was run eight times on 144 fixed problems of the training and selection families. On the blind families the base model, all seventeen last adapters and the early harvest were run eight times on 48 fixed problems. Intervals below are 95% intervals from a bootstrap over problems within families.

## Lineages grow apart, gradually (H1: supported)

Method is read in two ways. A mechanical instrument runs each program and records whether it only constructs an answer or goes on to improve it. A judge model compares pairs of programs written for one problem and says whether they use the same method.

The first table is the registered measure: at each probe step, the share of the variation in whether a program has an improvement phase that lies between lineages, within problems.

| Step | Training families | Selection families |
|---|---|---|
| 0 | 0.00 | 0.03 |
| 25 | 0.04 | 0.11 |
| 50 | 0.10 | 0.15 |
| 100 | 0.13 | 0.19 |
| 150 | 0.17 | 0.26 |
| 200 | 0.17 | 0.23 |
| 250 | 0.19 | 0.29 |
| 300 | 0.20 | 0.38 |

At step 0 the members cannot be told apart. From step 25 on, every figure is beyond what shuffled member labels give (p ≤ 0.01), and from step 75 on the same holds within each learning-rate stratum. The share keeps growing over the whole horizon and is larger on the families no member trains on. The evaluations with eight samples give the same picture: 0.04 and 0.10 at step 25, 0.21 and 0.37 at step 300.

The judge shows the same thing from the other side. The figure is the share of pairs of programs for one problem that it calls different in method.

| Pair | Step 25 | Step 300 |
|---|---|---|
| Two attempts of the base model | 29% (23 to 35) | |
| Two attempts of one member | 29% (26 to 33) | 14% (11 to 17) |
| Attempts of two different members | 37% (34 to 41) | 45% (42 to 48) |

A member's own programs become more alike, and the programs of different members become less alike. On the training families two attempts of one member differ in 4% of pairs at step 300, against 38% for two members. On the selection families the figures are 23% and 53%. At step 25 a member still varies as much as the base model does.

Readers checked the judge on 120 pairs, each read twice. The readers agree with each other on 118 pairs and with the judge on 88% of labels. Where the judge says different, 75 of the readers' 82 labels say so too. Both readings were made by the same reader model, so they count as one independent check, not two. The readers also marked, for each of the 240 programs, whether it has an improvement phase. The mechanical instrument agrees with them on 220 (92%). It misses some searches that start from an empty answer, mostly on max-cut, and it reads a few orderings as improvement.

## Members spread out, and most lose something (H2: supported)

| | Base model | Members at step 25 | Members at step 300 |
|---|---|---|---|
| Score, training families | 0.32 | 0.35 to 0.40 | 0.39 to 0.57 |
| Score, selection families | 0.23 | 0.25 to 0.31 | 0.18 to 0.38 |

On the selection families a member's score is known to about ±0.02, and the members span 0.20. Eleven members end above the base model, three below it and two level with it. The lower learning rate did better: its eight members average 0.31 on the selection families and the other eight 0.25.

What the long life taught is mostly to write programs that run. Answers shortened from about 1,580 tokens to about 680, and the share cut off by the token limit fell from 13% to almost none. On families where the base model often fails to produce a valid program, members gained a lot. On families where it already did well, they gained nothing or lost.

Degradation is real too. On the black-box family, where a program must search by calling a function it is given, the base model scores 0.31. At step 25 thirteen members were still between 0.21 and 0.39. At step 300 twelve are at 0.13 or below and eight at 0.02 or below, because their programs no longer run. The cause is one line. The black-box family is the only one whose function signature uses a name from Python's `typing` module, and a program that does not import that name crashes before it starts. No training family needs the import, and most members stopped writing it: nine members crash on it in two thirds or more of their programs. Only one member ends above the base model there, and that member is the harvest.

## The harvest (H3: supported, with a modest effect)

Members were ranked by their score on the selection families. The first is m16, a member of the lower learning rate, followed by m10 and m12.

| | Selection families | Blind families |
|---|---|---|
| Base model | 0.234 | 0.302 (0.279 to 0.324) |
| m16, harvested | 0.384 | 0.358 (0.343 to 0.372) |
| Median member | 0.299 | 0.288 (0.278 to 0.296) |
| Member chosen by training score, m04 | 0.311 | 0.251 (0.232 to 0.271) |
| Wide baseline | 0.294 | 0.359 (0.342 to 0.378) |
| Early harvest, m02 at step 25 | 0.306 | 0.277 (0.261 to 0.293) |

| Comparison on the blind families | Difference |
|---|---|
| Harvested member minus base model | +0.056 (+0.029 to +0.085) |
| Harvested member minus median member | +0.070 (+0.057 to +0.086) |
| Harvested member minus member chosen by training score | +0.106 (+0.083 to +0.130) |
| Harvested member minus wide baseline | −0.002 (−0.024 to +0.021) |
| Best of four random members minus wide baseline | −0.038 (−0.060 to −0.018) |
| Harvested member minus early harvest | +0.080 (+0.061 to +0.099) |

- **The harvest is better than where it started and better than the typical member.** Both registered comparisons hold, and selection and blind scores are correlated across members (rank correlation 0.55, p 0.014).
- **The effect is modest.** Of its lead of 0.150 over the base model on the selection families, m16 keeps 37% (19 to 57) on the blind families. It is third of sixteen there. The best member on the blind families, m14 at 0.430, was tenth by selection.
- **The typical member is no better than the base model on the blind families.** Six of sixteen are above it. Long training on one's own attempts does not by itself carry over.
- **Choosing on unseen families matters.** The member with the best training score, m04, is twelfth of sixteen on the blind families.
- **Much of the ranking's signal is the learning rate.** Within the lower-rate stratum the rank correlation is 0.26 (p 0.27). Within the higher-rate stratum it is 0.57 (p 0.08), but that stratum's own harvest does not beat the base model (−0.010, −0.038 to +0.022).
- **m16's lead on the selection families comes largely from one family.** It is the only member above the base model on the black-box family, 0.44 against a median of 0.03. The blind families have no family of that form, and m16 still leads the median there.

## The wide baseline, replicated

The wide baseline made four times as many attempts per problem and cost as much as four members. In the run it matched the harvest of all sixteen on the blind families and beat the best of four random members, the comparison at equal cost, by 0.038.

That was one lineage. After the opening the baseline was therefore trained three more times, on the same course under new seeds, two at a learning rate of 5e-5 and one at 2.5e-5 (`wide-replicas`). The replicas were run on the same blind problems. Those were already spent, so the figures replicate a baseline and verify nothing about a harvest.

| Wide member | Learning rate | Training families | Selection families | Blind families | Minus harvested member | Minus best of four members |
|---|---|---|---|---|---|---|
| In the run | 5e-5 | 0.571 | 0.294 | 0.359 (0.342 to 0.378) | +0.002 (−0.021 to +0.024) | +0.038 (+0.018 to +0.060) |
| Replica, seed 1018 | 5e-5 | 0.548 | 0.313 | 0.213 (0.190 to 0.238) | −0.144 (−0.169 to −0.118) | −0.108 (−0.132 to −0.083) |
| Replica, seed 1019 | 5e-5 | 0.576 | 0.303 | 0.314 (0.290 to 0.336) | −0.044 (−0.075 to −0.013) | −0.008 (−0.031 to +0.016) |
| Replica, seed 1020 | 2.5e-5 | 0.562 | 0.330 | 0.315 (0.302 to 0.328) | −0.043 (−0.065 to −0.021) | −0.006 (−0.022 to +0.008) |

The base model scored 0.301 on the blind families in the replicas' evaluation and 0.302 in the run's.

- **The run's wide member was a lucky draw.** The four wide members average 0.300 on the blind families, which is the untrained model's score, and the three replicas average 0.281. The harvested member beats each replica.
- **At equal cost the population is level with a wide member or ahead of it.** The best of four random members scores 0.321. Two replicas are level with that and one is 0.108 below it.
- **More attempts per update buy training score and not transfer.** All four wide members are at the top of the population's range on the training families (0.55 to 0.58, against 0.39 to 0.57 for members). On the unseen families they sit inside it.
- **Two families decide a wide member's blind score.** Two of the four kept the base model's level on closest string (0.61 and 0.64) and two lost it (0.15 and 0.27). Two learned to write valid tours for the travelling salesman (0.31 and 0.32) and two did not (0.05 and 0.09). The run's wide member is the one that did both. Their selection scores, all between 0.29 and 0.33, say nothing about which is which.
- **The lower learning rate changed nothing on the blind families** (0.315 against 0.314 for the nearest replica), on one seed.

## A member's method is its own and coherent, but not what makes it better (H4: first half supported, second half refuted)

Across the sixteen members, the share of programs with an improvement phase on the training families goes with the same share on the selection families (rank correlation 0.86) and on the blind families (0.70). Local search gives 0.76 and 0.78. A member's habit is the same on problems it never saw.

The habits are far apart. One member, m09, never writes an improvement phase on any family. Another, m13, writes one in 56% of its programs on the training families, 93% on the selection families and 76% on the blind families.

The habit does not explain the score. Given a member's training score, its share of programs with an improvement phase has no relation to its blind score (partial rank correlation −0.12, p 0.66, and +0.01 for phases that work). The best member on the blind families, m14, writes an improvement phase in 2% of its programs there, and the fourth best, m09, in none. Another member with the same habit, m06, is among the lowest at 0.212. The training score itself goes only weakly with the blind score (0.43, p 0.05).

In the protocol's terms, a member's way of working is its own and coherent. It is not consequential.

## The long horizon is needed (H5: supported)

The same harvest rule applied at step 25 picks m02, which scores 0.277 on the blind families, no better than the base model. The harvest at step 300 is 0.080 above it. m16 itself was eighth by selection at step 25. What distinguishes the members worth picking is not there early.

## Where the gains and losses are

| Blind family | Base model | Median member | Members above base | What changed |
|---|---|---|---|---|
| Closest string | 0.62 | 0.33 | 3 of 16 | Programs still run, and give worse answers |
| Colouring | 0.58 | 0.56 | 6 of 16 | Nothing |
| Vehicle routing | 0.24 | 0.15 | 2 of 16 | Fewer valid programs, worse answers |
| Strip packing | 0.00 | 0.00 | | Almost no model writes a valid program |
| Travelling salesman | 0.10 | 0.30 | 15 of 16 | Valid programs from 16% to 70% |
| Weighted tardiness | 0.27 | 0.40 | 14 of 16 | Valid programs from 66% to 99% |

The selection families show the same pattern. Members gain most where the base model's weakness was validity (linear ordering from 0.14 to 0.44, facility location), write better programs for max-cut, and lose the black-box family. More of the selection families than of the blind families are of the kind members gain on, which may be part of why the lead shrinks.

## What separates m14, m16 and the wide baseline

A follow-up on the existing attempts, without new training, asked why m14 leads on the blind families by 0.07 over both m16 and the wide baseline while it was tenth by selection.

| Gap | Size | From valid programs | From their quality | Largest family | Without that family |
|---|---|---|---|---|---|
| m14 minus wide, blind | +0.071 | +0.051 | +0.020 | Travelling salesman, 75% | +0.021 |
| m14 minus m16, blind | +0.073 | +0.032 | +0.041 | Travelling salesman, 70% | +0.026 |
| m16 minus m14, selection | +0.099 | +0.037 | +0.062 | Black box, 53% | +0.056 |

- **m14's lead is one family, and mostly validity.** On the travelling-salesman family m14 writes the same short nearest-neighbour program in 61 of 64 attempts. Its valid programs score 0.67 there, the same as the base model's valid ones. What it gained is that the program runs.
- **The others lose there by improving badly.** m16 and the wide baseline often start from a random tour and try 1,000 random changes, which ends near the trivial score or runs out of time. The wide baseline also often returns a tour with its first city repeated, which is invalid.
- **m14's habit is real.** It constructs an answer and stops, in nearly the same code every time, with the shortest programs of the three. That wins where the population's usual improvement step does harm and loses where a simple improvement helps: on max-cut m14 scores 0.28 and m16 0.59.
- **The selection ranking turned on two families.** m16's lead over m14 comes from the black-box family, where m14 omits the import, and from max-cut. Without those two it is −0.007.
- **Six families cannot rank members.** When families are resampled instead of problems, none of the three gaps is distinguishable from zero: +0.004 to +0.176, −0.015 to +0.182 and −0.021 to +0.219.
- **No member writes a proper local search for a tour.** The best blind score comes from a plain construction written without mistakes.

Detailed notes are on the compute side in `results/long-1/diagnosis/m14-m16-wide.md`.

## What this means for the idea

The idea has three steps: a model that learns only from its own attempts gradually becomes its own kind of model, most such models may degrade, and the best one is worth having because of how it works.

The first two steps are now observed. Individuation is gradual, it needs hundreds of steps, it reaches unseen families, and it includes loss as well as gain. The third step holds only in part. The best member is better than its starting point, and better than what one model given four members' compute reaches on average. But the lineage traits measured here do not account for that, and which model comes out ahead is decided by one or two families.

## Limits

- This is one run of one model size. The wide baseline has four seeds, three of them trained afterwards and run on blind families that were already spent.
- Each role has six families, and one family in each of the selection and blind roles is unusable because almost no program is valid (job-shop, strip packing). Intervals treat the families as fixed.
- The learning rate differs between halves of the population and accounts for much of the spread.
- Method is measured by one mechanical trait and by a judge's comparison. Traits not measured may matter for the score.
- The blind families are spent. A further run needs new ones.

## Reproduction

The run's config is `configs/run/long-1.yaml` and its manifest `docs/harvest/long-1.yaml`. The replications of the wide baseline are `configs/run/wide-replicas.yaml` and `docs/harvest/wide-replicas.yaml`. The two configs and the code that reads these runs are at the tag `single-attempt-engine-2026-12-21`. The commands are in [dev/ENGINE_NOTES.md](../dev/ENGINE_NOTES.md) and [dev/OPEN_TASKS_NOTES.md](../dev/OPEN_TASKS_NOTES.md). Reports are kept on the compute side under `results/long-1/`: `run-report.txt` for the probes, `harvest/report.txt` for the blind comparisons and `comparison/report/` for the judge.
