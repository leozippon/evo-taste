# Proposal: a refinement run

This is the proposal for the run after the long-horizon run. Nothing in it is registered. It says what the long run left open, what has been measured since without training, and what the next run should be. On 21 December the user approved the build, the new families and the training pilot, and moved the phase to the Zenith platform, which changes the platform, the size and the family count as described below. The last section says what is decided and what is checked in again after the pilot. Before the long run the proposal becomes a protocol that replaces [protocol.md](protocol.md).

## What the long run left open

The long run showed that members grow a way of working of their own and that the best of them can be picked, modestly. It did not show that the best member is better because of how it works ([findings/long-horizon-run.md](../findings/long-horizon-run.md)). Two things stood in the way.

**Whether a program runs decided most of the score.** On unseen families the members gained where the untrained model often failed to write a valid program and lost where it was already good. Twelve of sixteen members stopped writing an import line that one unseen family needs, and lost most of their score there. A member's method added nothing to its training score in explaining its blind score. A new reading of the same evaluations says how deep this goes. Across the twelve unseen families, a member's score on one family says little about its score on another: the reliability of a single family is 0.17. The member picked on some of those families leads the median member on the others by about 0.035, whether two families are used for the pick or eight. What separated the members was mostly which families their programs still ran on, and that is particular to each family.

**One attempt leaves little room for strategy.** The untrained 4B model, given four independent attempts and a check on two practice instances, scores 0.435 on the selection families. The trained members' single attempts score 0.28 to 0.36 there. Most of what 300 steps bought on unseen families can be had from the untrained model by drawing four times. The task rewarded a good first draft and nothing after it.

## What was measured since

A census runs a model through episodes without training it ([findings/refinement-census.md](../findings/refinement-census.md)). An episode is four turns on one problem. After each turn the program is run on two practice instances and the model is told what happened. The episode returns the program with the best practice score, and that program's score on the hidden instances is the episode's score. The census sets this against the best of as many fresh first attempts, because a gain over the first turn can be nothing but choosing among more attempts.

| Untrained model, episodes that start from a given valid program | Answer limit | Episode's score after 4 turns | What feedback adds over as many fresh attempts |
|---|---|---|---|
| 4B | 4,096 | 0.489 | −0.022 (−0.038 to −0.005) |
| 9B | 4,096 | 0.51 | +0.03 to +0.06 |
| 27B | 4,096 | 0.667 | +0.005 (−0.023 to 0.037) |
| 27B | 6,144 | 0.684 | −0.041 (−0.060 to −0.020) |

Five results shape the proposal.

- **Untrained, a turn with feedback is worth no more than a fresh attempt.** That holds for the 4B and the 27B, and for the three 4B adapters of the long run that were measured. Only the 9B gains, by repairing: more than half of its first programs do not run. An earlier reading credited the 27B with a lead of 0.06 to 0.08. That lead came from its first answers being cut off at the token limit in a third to a half of the cases, and its later answers far less often. Set against first attempts that were complete, it is gone, and at the larger limit, where two thirds of first answers are complete, four fresh attempts beat an episode by 0.04.
- **The 27B is in another class as a programmer.** Its valid programs score 0.65 to 0.70 against 0.48 to 0.50 for the 4B, and its episodes return 0.667 against 0.489. The 9B is dropped: half of its programs still do not run at the fourth turn, and it ends close to the 4B.
- **The 27B's revisions are aimed, and the 4B's are not.** When the 27B's revision of a working program runs, it is better in 45 to 57% of cases and worse in 17 to 23%. The 4B's has exactly the same score as before in 41 to 67% of cases. What keeps the 27B from beating fresh attempts is that a third of its complete answers do not run, at the fourth turn as at the first, and that a chain of revisions varies less than fresh attempts do.
- **A given starting program takes zeros out of the score.** When an episode starts from the family's trivial valid program, the program it returns runs on the hidden instances in 97% of the 27B's episodes and 99.7% of the 4B's, and the 27B's score after four turns is 0.667 against 0.632 without.
- **There is far to go.** The 27B's episodes return 0.67 to 0.68 where the standard heuristics score 0.67 to 0.76 and the strong ones above 0.95.

So for an untrained model an episode is worth as many fresh attempts at most. That sets the question of the run: whether a lineage can learn to make a turn worth more than a fresh attempt. An episode leaves a member free to set aside what came before and write something new, so a member that uses its turns well can do at least as well as fresh attempts, and better if the feedback is worth anything. The untrained 27B does worse by 0.04. A member that learns to do better has acquired a way of working that is consequential by construction and is measured against a known baseline.

## The environment

| | Long run | Proposed | Why |
|---|---|---|---|
| Unit of work | One attempt at a problem | An episode of four turns on a problem, each turn a complete program, with feedback from two practice instances after each turn | Diagnosing and improving a program can only pay if there is a next turn. |
| Start | The problem statement | The statement and the family's trivial valid program, with its feedback | The interface is on the page in every episode, so forgetting it cannot zero a score. |
| Reward | The program's score on hidden instances, 0 if it does not run | The hidden score of the episode's best program by practice score. The given program counts until a turn beats it | A failed attempt costs a turn and not the episode. Score differences then come from how far a member improves a program. |
| Feedback | None | Status, score and what 0.3 and 1 stand for, the objective value beside the trivial and the reference value, processor time used against the limit, the line of a crash, which program counts so far | The models misread a bare score, do not know time is left, and repair a crash far more often when its message says where. |
| Answer length | Return reduced beyond 2,048 tokens, limit of 4,096 | No reduction, limit of 6,144. An answer that reaches the limit loses its turn and is told so | A capable model needs its reasoning. Told to be brief, the 27B's programs crash half the time and it returns 0.49 where it returns 0.65 with its reasoning. At 4,096 tokens it loses half of its first answers, at 6,144 three in ten. |
| Turns | One | Four | Turns five to eight add 0.07 to the untrained 27B's score where the first four add 0.32, at twice the cost. A conversation of eight turns reaches 16,000 tokens on average and can outgrow the server's context of 32,768. Four turns at the proposed limit always fit. |
| Statements | As written | Two sentences corrected, in generalised assignment and strip packing | Each invited one mistake that made most programs of that family invalid. |

Hidden scores are never shown to a member. The program that counts is chosen on the practice instances and paid on the hidden ones, so fitting a program to the practice instances does not pay.

The feedback asks for an improved complete program and leaves open how. The untrained 27B rewrites the whole program at every turn, and a third of its rewrites do not run. Whether a member comes to rewrite or to edit, to build on its best program or on its last, is its own.

The system sentence, the episode's other words and its settings are written into the run's configuration when the run is prepared, and into every evaluation manifest. A run plays the words it was prepared with, so a later change of the words cannot reach a prepared run.

Nothing is added to keep a member from forgetting. With the given program on the page and a crash line in the feedback, the failure that cost the long run's members most cannot recur as a zero, and a member that degrades in other ways is still left alone.

## Credit

A member is updated once per step on its own episodes, as before. What changes is what a turn is credited with.

Each turn is credited with the change it and the turns after it made to the episode's score: the episode's final hidden score minus the hidden score the episode would have returned had it stopped before that turn. This is weighed against the member's other episodes on the same problem at the same turn. A first turn is thus credited with everything the episode gained over the given program, and a last turn only with its own improvement. A turn whose program becomes the one that counts and is worse on the hidden instances is charged for it.

The untrained 27B's episodes say this credit carries a signal with two episodes per problem. The two episodes differ in credit at the first and second turn in more than four cases out of five, at the third in three out of four, and at the fourth in half. They also say that choosing on the practice instances costs nothing: the returned programs score 0.667 on the hidden instances where the best turn by hidden score would give 0.675.

One thing about the update itself changes. The learning rate rises linearly over the first ten steps. An adapter starts at zero, and the optimiser's first update then moves every one of its weights by the full learning rate, whatever the episodes earned. In the pilots that one step was a fifth of all the movement of fifteen steps and set the direction of the first large change in how members answer (see "The training pilot").

Nothing else changes: no penalty for moving away from the base model, no replay, no correction.

## Model

The recommendation is the 27B.

| | 4B | 27B |
|---|---|---|
| Episode's score, untrained | 0.49 | 0.67 |
| Score of its valid programs | 0.48 to 0.50 | 0.65 to 0.70 |
| A revision of a working program, when it runs | The same score in 41 to 67% of cases | Better in 45 to 57%, worse in 17 to 23% |
| What feedback adds over fresh attempts, untrained | −0.02 | 0.00 to −0.04 |
| Cost of one member for one step of 12 problems, 2 episodes, 4 turns, measured in the pilots | 16 to 20 card-minutes | 34 to 49 card-minutes |
| Training sixteen members for 150 steps | 640 to 800 card-hours | 1,400 to 2,000 card-hours |
| Trained on open tasks before | Yes, the long run | No |

Neither model gains from feedback untrained, so this is a judgment and not a measured advantage. The case for the 27B is that it has what refinement would be made of: programs worth improving, and revisions that go the right way more often than not. The 4B mostly writes the same program again. The price is two to three times the cost per member, and a platform whose cards come and go. With the share of cards Zenith's queue has given so far, that price may decide the matter: see the sizes under "Population, horizon and baselines".

Two things about the 27B are not yet known and are what the training pilot is for. It has only been trained on single-answer problems, and an episode with reasoning is a row of about 10,000 tokens where its trainer has so far handled 4,096.

Zenith has room for a larger model, and its shared disk already holds one of the same family, a mixture-of-experts model of 122 billion parameters with 10 billion active per token. Whether it is worth its cost is measured before it is considered: one census of the untrained model on the same problems, about 15 card-hours. If its episodes score at least 0.05 above the 27B's, it gets a training pilot of its own before the long run's model is fixed. Otherwise the 27B stays. It needs two cards to serve and more to train, so it would cost several times the 27B per member.

## Platform

The run moves from four local cards to Zenith, on cards with 80 GB.

- **Jobs.** Every member trains in a low-priority job of its own. Low-priority jobs cost no card-hours on this account and are the only class it may submit. They can be stopped at any moment, so a member resumes at its last finished step and reproduces what an uninterrupted run would have done. Ranking, harvest and reports are separate commands that read the members' state from disk.
- **Cards.** Generation and training alternate within a step, so the server and the trainer take turns on one card per member where the local layout held two cards and left each idle half the time. The setup measures whether the restarts cost little enough.
- **Queue.** The low-priority queue gives this account a share of cards that it reports while a job waits. Over the pilot's first three days that share swung between none and four cards within hours. Jobs of ours were stopped after ten minutes and after thirteen hours, for some hours three ran side by side, and for others none held a card. Once the platform ended two requests that were still waiting for a card. A stopped member is submitted again and resumes at its last finished step. The supervisor keeps a fixed number of a run's jobs running or queued and waits longer after each quick stop. Sixteen members side by side, which the size below assumed, are out of reach at this share.
- **Storage.** Everything is kept in the user's personal storage, which has a hard quota of 100 GiB shared with other projects. The shared dataset disk is read-only for this account and publishing to it is an administrator's act, and the platform's public area is not for personal data. Models that the shared disk already holds are read from there. The 27B is not among them. A job fetches its public weights into its memory-backed space, which takes 65 minutes, and starts work only when every file matches the hashes kept in the repository. On 22 December the user allowed old unused weights of other projects to be cleared, which freed 9 GiB. A cache of 10 GiB on personal storage held a third of the model, and a job that copied those files first started its work after 42 minutes. The cache was halved to make room for a second pilot's members, and a job start now takes 45 to 64 minutes. The whole model needs 31 GiB there and would start a job within minutes. A 27B member needs 2.8 GB to resume, so the pilot's four members fit and sixteen members with their records do not: the long run would need about 45 GiB for the members.
- **Sandbox.** Zenith's containers forbid the kernel namespaces the local sandbox is built on. Programs there run in a second sandbox that confines them by an unprivileged user, a changed root directory and a filter on system calls, with the same limits and the same scoring. It is selected by configuration and tested to give the same scores as the local one.
- **Scores across platforms.** A program's time limit is processor time, so scores measured on Zenith are compared with baselines measured on Zenith. The untrained model is run again there.

## Population, horizon and baselines

- **Members.** Sixteen copies of the 27B, as many as in the long run, all started from the bare model, differing only in their seed, at one learning rate chosen by the pilot. No member is rescued or replaced. The idea is about a population and its outliers, and the population is where the platform's room is spent first.
- **Failure.** A member has failed when, at two consecutive probes, it gains less than a tenth of what the untrained model gains over the given program on the training families. Such a member returns the given program nearly every time. Its turns then earn no credit, its updates are empty, and it can no longer change. It stops and stays in the population. The pilot showed a way of failing that this rule does not see: a 27B member whose answers after the first turn were cut off in 71% to 98% of cases still returned a program of its first turn often enough to stay well above the threshold. Whether such a member counts as failed is decided at the check-in. The long run's rule, half the untrained model's score, does not carry over: the given program alone scores 0.3, so that rule could never be met by the 4B and only barely by the 27B. A member that merely does badly is left alone.
- **A step.** Twelve generated problems, one of each training family, two episodes each, one update.
- **Horizon.** 150 steps, 3,600 episodes and 14,400 programs per member, as many programs as a member of the long run wrote. Adapters are kept and members probed every 25 steps.
- **Baselines.** The untrained model under the same episodes. For the untrained model and for every member, the best of as many fresh attempts of its own, which shows what its turns add. The median member and the member chosen by its training score. The harvest made by the same rule at step 25.

A wide member is left out. Four seeds of it averaged the untrained model's score in the long run, and for a 27B one wide member costs as much as four members.

| Size | Training | Probes, harvest and blind evaluation | Elapsed on two cards | Elapsed on one card |
|---|---|---|---|---|
| 16 members of the 27B, 150 steps (planned) | about 1,600 card-hours | about 500 card-hours | about 6 weeks | about 3 months |
| 8 members of the 27B, 150 steps | about 800 card-hours | about 250 card-hours | about 3 weeks | about 6 weeks |

These are estimates from the censuses and from the 27B's earlier training on the local cards, at 40 card-minutes per member and step. The pilot measures the real cost on Zenith. The elapsed times are the card-hours divided by the share the queue has given so far, before waits, stops and the hour every job start spends fetching the weights.

At that share the planned size does not fit a run of a week or two, so the model and the size are open again at the check-in. The alternative is the 4B on the three or four local cards. Its pilots measured 16 to 20 card-minutes per member and step, where 6 had been estimated, so sixteen members for 150 steps take 640 to 800 card-hours, seven to nine days on four cards. Eight members take half of that.

## Selection and harvest

The long run ranked members by their mean score on six families, at two learning rates. Three changes make the ranking steadier.

- **One learning rate.** In the long run the rate decided more than the member did: the lower-rate members took seven of the first nine places.
- **More families that can tell members apart.** Four of the twelve unseen families could not: every valid program scored about the same, or nearly none was valid. From the long run's evaluations, the ranking by six unseen families agrees with the ranking by six others at 0.55. Fourteen usable families would bring that to about 0.74, and eighteen to about 0.79.
- **Ranking by mean rank.** Each selection family ranks the members, and a member's place is its mean rank over the families. One family on which a member is far ahead then counts as one first place and no more. Applied after the fact to the five selection families of the long run that could tell members apart, this rule picks the member that came second of sixteen on the blind families, and agrees with the blind ranking at 0.62 against 0.55 for the registered rule. The report also gives the pick with each family left out in turn.

Members are evaluated the way they train: by full episodes on fixed problems the training stream never draws.

## Families

The six blind families are spent. The twelve unseen families of the long run become selection families, and the twelve training families stay. New blind families have to be written, and this time a family has to pass a usability gate before it can take a role.

1. **Write** new families of kinds not yet present, each with its generator, its strict check, its four reference programs and its self-test. A kind is kept only if its scale separates a greedy program from a strong one and the strong one from its own long run, and if no short exact method, an integer program included, reaches the top within the time limit. An independent audit then attacks every family with programs of its own. The aim was twenty-four. Eighteen stand: thirty-five kinds were tried in four batches, seventeen failed these tests or an audit and were removed, and the last batch of six yielded none, so the writing stopped there. Eighteen are still three times the six blind families of the long run: a single family says little about a member, so more families sharpen both the selection and the blind test.
2. **Gate.** The untrained model is run through episodes on every new family and on the twelve old unseen ones, four fixed problems and eight episodes each. A family passes if the self-test finds no defect in its problems where the census runs and if all four of these hold:
   - at most 75% of its episodes end with nothing better than the given program,
   - at most 50% of its episodes end within 0.02 of the reference,
   - the episodes' scores spread within a problem, with a standard deviation of at least 0.05,
   - at most 75% of its valid programs score within 0.02 of their problem's most common score.

   An episode ends with nothing better than the given program when its score is 0.31 or less, and within 0.02 of the reference when it is 0.98 or more. The spread is one standard deviation per family, taken over its episodes' scores less the mean of their problem. The last measure counts every program of turns one to four that scores above zero, and a problem's most common score is its most frequent score rounded to 0.01.

   A problem has a defect when a reference program is not valid and reproducible, when the given program does not score 0.3, or when the four reference programs are not in order. A standard or strong program that lands just outside the band it was calibrated to is reported and is no defect: seven of the 144 fixed problems of the new families do, by at most 0.026.

   The thresholds were set on the 27B's census of the twelve training and six old selection families, before any model ran on a new family. There bin packing, the one family known to be flat, fails the last two (a spread of 0.03, and 94% of its valid programs at one score). The other seventeen pass with room: their spreads are 0.07 and more, at most 56% of their valid programs share a score, at most 66% of their episodes end at the given program and at most 28% at the top. A family in which more than half the turns give no valid program also gets a reading of its invalid programs. If the reading finds a sentence in the statement that invites them, the statement is corrected and the family gated once more. A new family that fails takes no role, and an old one that fails is not a selection family.
3. **Draw.** A seeded draw, recorded before it is made, assigns the new families that passed: two in three blind, the rest selection. Its seed is 20261222, fixed before the gate ran. The families that passed are sorted by name and put in one seeded random order, and the first two thirds of that order, rounded to the nearest whole family, are blind. The independent audit grades how far each new family's method is shared with a family the members train or are selected on, on a fixed scale from none to strong. Strong means that the other family's strong program, with only its objective replaced, would be a strong program here. A family graded strong is a selection family and stays out of the draw, so that the blind test is of kinds the run has not seen. The grades are fixed before the draw: none of the eighteen is strong, eight are moderate, eight weak and two none. Every family that passes the gate therefore enters the draw, and the blind result is also reported apart for the families graded none or weak.
4. **Seal.** From the draw on, no model is run on a blind family and nothing about the environment changes, until the harvest ranking is committed.

The gate runs the untrained model on families that will become blind. That is the price of not finding out at the opening that a blind family cannot tell members apart. It is safe because it happens before the draw, on all new families alike, with no trained member's program in view and the environment already fixed.

The gate is read on the untrained 27B on Zenith and, with the same problems and thresholds, on the untrained 4B on a local card, since the model is open again. The draw uses the gate of the model the population is trained on.

## Hypotheses

The five hypotheses of the long run are kept, read in the new environment, and one is added.

| | Claim | Refuted if |
|---|---|---|
| H1 Gradual divergence | Lineages come to differ in how they refine a program, and the difference grows with training time. | The share of the variation that lies between lineages is no larger than under shuffled labels, or does not grow. |
| H2 Spread and failure | Members end on both sides of the untrained model on selection families, by more than evaluation noise. | The variance between members is within noise. |
| H3 Harvest | The member ranked first on selection families beats the untrained model and the median member on blind families, and selection and blind rankings agree. | The lead is within noise of either, or the rank correlation is not above zero. |
| H4 Coherence and consequence | A member's way of refining on training families predicts its way on blind families, and explains its blind score beyond its training score. | Either correlation is not above zero. |
| H5 Horizon | The harvest at the full horizon beats the harvest at step 25 on blind families. | The late harvest is within noise of the early one, or below it. |
| H6 Refinement | On blind families the harvested member's episodes beat as many fresh attempts of its own, set like against like. The untrained model's do not. | Its lead is within noise of zero. |

H4's second half is the one the long run refuted, and the environment is built to give it a fair test: with zeros out of the score, what is left to differ is how a member improves a program. H6 separates a member that has learned to refine from one that has only learned to write a better first program.

With sixteen members the rank correlation in H3 has the modest power it had in the long run. The comparisons of the harvested member with the untrained model and the median member, which rest on problems and not on members, carry H3.

How a member refines is read mechanically from its episodes: how much of the previous program a revision keeps, whether it builds on the best program or on the last, what it does after a crash, whether it spends the time that is left, and the improvement phase of its programs as in the long run. The judge and its readers are kept for pairs of returned programs.

## What could go wrong

- **Members may only learn to write a better first program.** Then a turn stays worth no more than a fresh attempt, H6 fails, and the run is the long run again with zeros out of the score and a stronger model. H1 to H5 still get their test, and that outcome is a result: long training on one's own episodes does not teach refinement at this scale.
- **Running programs still count.** A third of the 27B's complete answers do not run, and a third of its first answers are cut off even at the larger limit. A member that mends either gets more useful turns, and every member can learn that, as every member of the long run learned to write valid programs. The reports therefore keep two things apart at every probe: the share of turns that produce a running program, and how much a running program improves on the best so far.
- **The 27B may not train well here.** That is what the pilot is for.

## The training pilot

No long run starts before a pilot has shown that training in this environment works at all.

Four members of the 27B, two at a learning rate of 1e-4 and two at 2e-4, train for 30 steps on Zenith as low-priority jobs, with probes at steps 0, 15 and 30. The rates come from the 27B's training in November, where it moved slowly at 1e-4 and ran away from the base model after ten steps at 3e-4. It takes about 100 card-hours and about a day. It answers four questions, and the long run goes ahead only if the first three are answered yes at one of the rates.

1. **Does it fit and what does it cost?** A step trains without running out of memory, at no more than 60 card-minutes per member.
2. **Is there a learning signal?** The members' episode scores on the training families rise over the pilot, beyond the noise between probes.
3. **Does the reward hold up?** Members do not collapse into returning the given program, and their programs do not stop running: the share of episodes that return the given program and the share of turns that crash stay within reach of the untrained model's.
4. **How fast do members change?** The distance from the base model and the first differences between members set the learning rate and confirm or shorten the horizon.

The pilot also reads what the members' turns add over fresh attempts at step 30. That is not a condition, because thirty steps may be too few to move it.

A twin of the pilot runs on the 4B on three local cards: the same stream of problems, the same fixed problems and probes, and four members at 5e-5 and 1e-4, the 4B's rates in the long run and twice that. It was added when the queue's share became known, and it answers the same four questions for the smaller model.

On the 4B the twin answered the fourth question sooner than expected. At 1e-4 both members rose at first and were below their start by step 30, one by answers too long to finish and one by short programs without an improvement phase. At 5e-5 both were still rising at step 30. Thirty steps cannot tell a rate that keeps a member rising from one that only makes it fall later, so a horizon pilot follows 4B members for 150 steps on the same stream, at 5e-5 and 2.5e-5, with a probe every 25 steps. It is exploratory and selects nothing.

On the 27B the pilot answered the first question yes and the second no at both of its rates. A step takes 34 to 49 card-minutes and fits in 59 GiB. By step 15 no member had gained, and three of the four grew their answers into the answer limit within 20 steps, where an answer is cut off before its program. A second pilot therefore repeats it under the same seeds at 5e-5 and 2.5e-5, for 60 steps with a probe every 15.

The member at 2e-4 that was followed to its probe at step 15 had failed by length. Its answers after the first turn were cut off in 71% to 98% of cases, it returned the given program in 42% of its episodes against 10% at the start, and it had lost 0.13 on the training families and 0.17 on the selection families.

The one member at 1e-4 that ran all 30 steps failed the same way, only later. Its first answers shortened over the first ten steps and then grew, and over its last steps 62% to 75% of them were cut off. At step 30 it had lost 0.10 on the training families (standard error 0.03) and 0.07 on the selection families. No 27B member gained at 1e-4 or 2e-4.

Why answers grow was traced on the 4B at 1e-4, with two tests under the twin's seeds and two audits of the training records.

- The growth comes with the credit. A member whose credits are permuted within each comparison does not grow its answers. It shortens them to a few hundred tokens within a step or two.
- The updates themselves do damage at this rate. The member with permuted credit lost 0.11 on the training families in fifteen updates and nothing more in the next fifteen. The member with earned credit under the same seed lost 0.03. What the credit teaches makes up for most of the damage and not for all of it, which is the case for a lower rate over more steps: half the rate and twice the steps add up the same signal with less of the noise.
- Learning only from the better attempts changes nothing. A member with positive weights only grows its answers like the others.
- The first update sets the first change. It moves every adapter weight by the full learning rate, and the direction it happens to take, toward the longer or the shorter answer of its pairs, gives the direction of the first change in answer length in ten of thirteen members. No defect was found in the trainer.
- The later growth is not explained. From the third update on, no measure of what a step's pairs favoured predicts the step's change in length, and yet nearly every member with earned credit ends with longer answers than it had after its first update.
- The untrained 27B overruns the limit before any training, in 30% to 39% of its first answers, and is told of the limit only after an answer has been cut off.

One change follows for runs prepared from now on: the learning rate rises over the first ten steps. A test on the 4B repeated the twin's two members at 1e-4 with the warmup. The two members parted. One gained 0.035 on the training families by step 30 (standard error 0.015) and 0.026 on the selection families, as much as a member at 5e-5 gains in 50 steps. The other lost 0.02 and 0.03, and came to return the given program in 34% of its episodes. Without warmup both twins were below their start by step 30. So the warmup does not make 1e-4 safe. It makes it a rate at which lineages part within 30 steps, where at 5e-5 and below every member gains about 0.04 in 50 steps and then stands still. Three more lineages are followed at 1e-4 with warmup for 100 steps, to see whether a member that gains there keeps its gain.

A second change was tried and withdrawn: a sentence in the first message that states the answer limit. The two runs prepared with it show what it does to the untrained models. The 4B is unchanged. The 27B's first answers are cut off less often (21% to 25%), but it reasons less before its code, its later turns crash in 17% to 19% of cases against 7% to 13%, and its episodes score about 0.03 lower. That is what telling the 27B to be brief did in the census. So the limit itself is the 27B's difficulty here, stated or not: what the model does to stay under it costs it programs that run. The second 27B pilot now holds one member at each rate with the sentence and one without.

No pilot's members are carried into the long run.

## Work and time

| Stage | What | Time |
|---|---|---|
| Platform | Environment, weights and code on Zenith. The second sandbox. Submitting, resuming and reading jobs. One job that proves the path. | 1 to 2 days, beside the build |
| Build | Episodes as the one path for training, probes, evaluation and the census. Credit by turn. Long rows on the 27B trainer. Members as resumable jobs on one card. Crash line in the feedback, the two statements, settings recorded. Ranking by mean rank. Readings of how a member refines. | 3 to 4 days |
| Families | Eighteen new families, their audits, the gate, the draw. Runs beside the build. | 4 days |
| Pilot | Four members, 30 steps, and the census of the larger model. | 1 to 2 days |
| Check-in | The pilot's result, the model, the size and the protocol, before the long run. | |
| Long run | Training, evaluation, harvest, blind opening, report. | 7 to 9 days |

The single-attempt path is removed when episodes replace it, and one path remains. Every episode starts from the given program, and the first turns of a member's episodes are its fresh attempts. The finished runs stay readable with the code at the tag `single-attempt-engine-2026-12-21`.

## Left out on purpose

- **Longer memory across steps.** A member could carry its best program for a family from one step to the next. That is the natural next extension if four turns prove too short a horizon.
- **Culling.** No member is removed for doing badly. The idea needs the failures in the population.

## Decisions

Taken on 21 December, with the user's go-ahead for the phase and its move to Zenith:

1. **Environment.** Episodes of four turns with feedback, starting from a given program. Untrained, a turn is worth no more than a fresh attempt, so what the run can newly show is whether training changes that.
2. **Platform.** Zenith, low-priority jobs, one card per member, personal storage.
3. **Families.** Eighteen new families, gated before a seeded draw into two thirds blind and one third selection, about twelve blind if all pass.
4. **Pilot.** Four members of the 27B for 30 steps, and one census of the larger model.

Checked in again after the pilot, before any long run:

1. **Model and place.** A population of the 4B on the local cards, a smaller population of the 27B on Zenith at the share its queue gives, or the first with a few 27B members beside it. The two pilots and the two gates are what the choice is made on. The larger model's census is only worth its cards if the queue's share grows.
2. **Size.** Sixteen members for 150 steps where the measured cost allows it, or fewer.
3. **Learning rate and horizon.** The pilots point to a lower rate over more steps than first planned. The horizon pilot and the second 27B pilot give the figures.
4. **The failure rule.** Whether a member whose answers are nearly all cut off has failed, and by what measure.
5. **The weights on Zenith.** A part of the 27B is cached on personal storage, and every job start still spends 45 to 64 minutes on the weights. Whether the remaining space is freed there or an administrator publishes the model on the shared disk, so that a job starts within minutes.
6. **The protocol** that replaces [protocol.md](protocol.md).
