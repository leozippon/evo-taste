# EvoTaste

EvoTaste tests whether the dynamics that make a single run of reinforcement learning collapse — early lock-in and the self-reinforcement of whatever a model happened to try — can be used across a population to grow models that each work in their own way, here called Taste. Many copies of one model learn independently and for a long time, each only from its own attempts. Most are allowed to stagnate, degrade or fail. The question is whether the best of them is a model worth having, and whether what makes it better is how it works. Compute efficiency is not a goal.

## How it works

Every member of the population is a low-rank adapter on the same frozen language model. All start from the bare model and differ only in their random seed.

1. **Tasks.** A member is given open tasks: optimisation problems that ask for a program and have no single correct answer. The program is run on hidden instances and paid between 0 and 1 for the quality of its results. Such tasks leave the method free and reward the choice, and they neither run out nor saturate ([design/open-tasks.md](design/open-tasks.md)).
2. **A long life of its own.** At every step a member works on a batch of freshly generated problems several times each and is reinforced on its own work, each try weighed against its other tries at the same problem. In the long run a try was a single attempt. The engine now plays episodes: four turns on a problem, each a complete program, with the sandbox's verdict on practice instances after each turn. Nothing pulls it back toward the base model, and members never share attempts or weights. Over hundreds of steps, what a member happened to try and be paid for shapes what it tries next.
3. **Tolerance.** No member is corrected, rescued or replaced. One that degrades is left alone; one that fails stops and stays in the population.
4. **Harvest.** At the end, members are ranked on families of problems none of them trained on, and the best is harvested.

Along the way the project measures how each member works and not only how well: whether its programs merely construct an answer or go on to improve it, by what kind of search, and whether the improvement does anything. That makes it possible to watch lineages grow apart, and to ask whether a member's way of working carries over to unfamiliar problems.

## How the result is kept honest

Picking the best of many runs invites a lucky winner. The families of problems are therefore split by seeded draws, made before their code was written, into training, selection and blind families. The harvest ranking is committed before the blind families are opened, the blind evaluator refuses to run otherwise, and every opening is logged. The harvested member is compared on blind families with the untrained model, with the median member, and with a single model given several members' compute.

A training run also finds every way of being paid without doing the work. Programs run in a sandbox, their answers are checked strictly on the host, time is counted in processor time, and the scorers are audited with programs written to cheat them.

The full protocol, including what would count as a refutation, is in [design/protocol.md](design/protocol.md). Progress and decisions are recorded in the [logbook](logbook/).

## What has been established

The long-horizon run of December 2026 is the first full test of this design ([findings/long-horizon-run.md](findings/long-horizon-run.md)). Sixteen members and one wide baseline of a 4B model trained for 300 steps each on 12 families of open tasks. Members were ranked on 6 further families and verified on 6 blind ones.

- **Members become their own, gradually.** At the start the members cannot be told apart by method. By step 300 two programs of one member differ in method in 14% of pairs and programs of two members in 45%, and a member's habits show equally on families it never trained on.
- **Members spread out, and most lose something.** On unseen families eleven members end above the untrained model and three below it. Most stop writing an import line that only one unseen family needs, and their programs crash there.
- **The harvest works, modestly.** The harvested member beats the untrained model by 0.056 and the median member by 0.070 on the blind families, and beats a harvest made at step 25 by 0.080. It keeps 37% of the lead it had over the untrained model on the selection families. The typical member is no better than the untrained model there.
- **How a member works does not explain how well it does.** A member's method tells nothing about its blind score that its training score does not. What carried over is mostly the ability to write programs that run.
- **One model given more attempts does not replace the population.** A single member given four times the attempts matched the harvest in the run. Three replications of it did not: across four seeds such a member averages the untrained model's score on the blind families.
- **Rankings turn on single families.** The best member on the blind families owes three quarters of its lead to one family, and the harvested member half of its selection lead to another. Six families per role are too few to rank members.

So the first two steps of the idea are observed: long training on one's own attempts individuates, and it includes degradation. The third is not: the best member is better than its starting point and than one model given more attempts, but not because of how it works.

Measurements without training have since asked whether a model improves its program when it is told what the sandbox made of it ([findings/refinement-census.md](findings/refinement-census.md)). For the untrained 4B and 27B models a turn with feedback is worth no more than a fresh attempt, and training on single attempts did not change that for the long run's members. The 27B is a far better programmer than the 4B, and its revisions go the right way more often than not. Starting from a given valid program takes zeros out of the score.

The design came out of three earlier stages.

- **Round 1** ([findings/main-run-1.md](findings/main-run-1.md)). A population of 36 members trained for 120 steps on procedural reasoning puzzles did not produce transferable Taste. All members learned the same broad lesson, the differences their seeding created were erased within tens of steps, and the member harvested on the selection suite ranked 27th of 36 on the blind suite. Longer single runs kept improving on their training tasks while losing ground on blind tasks.
- **Round 2 and a larger model** ([findings/round-2-pilots.md](findings/round-2-pilots.md), [findings/scale.md](findings/scale.md)). On real datasets with one correct answer per problem, members came to differ in manner and in which problems they solved, but every rule that pushed a member along its own direction amplified manner at the cost of accuracy. The reason is in the tasks: a model solves such a problem the same way every time, at 1.7, 4 and 27 billion parameters alike, and a second method, where one can be induced, earns nothing more.
- **Open tasks** ([findings/open-task-pilots.md](findings/open-task-pilots.md)). On problems scored by the quality of a program's results, a model's own attempts differ in method in about a quarter of pairs and widely in reward. In a first pilot of 40 steps every lineage learned to write programs that run, on the families it trained on only, and under that common lesson the lineages had begun to differ in method.

## Status

The long-horizon run is complete. Its harvest ranking was committed on 19 December 2026 and the blind families were opened once, so they are spent. Its wide baseline has since been replicated under three more seeds. No further run is registered.

The next run is described in [design/refinement-run-proposal.md](design/refinement-run-proposal.md): a population trained on episodes of several turns with sandbox feedback, to find out whether a lineage can learn to make a turn worth more than a fresh attempt. On 21 December the user approved its build, its new families and a training pilot, and moved it to the Zenith platform, where every member trains in a low-priority job of its own. The engine trains and evaluates by episodes. It has passed its end-to-end check and an independent audit, whose two defects are fixed. Eighteen new families are written and audited. They wait for a seeded draw that makes two thirds of them blind.

What the pilots show so far:

- Usability gate. The 27B passes all eighteen new families and all twelve older selection families. The 4B passes eleven and eight, and an audit found the failing families sound.
- 27B on Zenith. At learning rates of 1e-4 and 2e-4 no member had gained by step 15, and three of four grew their answers into the answer limit within 20 steps. One member at 2e-4 had failed that way by step 15: nearly all its later answers were cut off, and it had lost 0.13 on the training families. The member at 1e-4 that ran its 30 steps had lost 0.10 by the end, with most of its answers cut off. A second pilot at 5e-5 and 2.5e-5 is running. With four jobs the platform stopped one of ours about every 25 minutes, so only two members train for now, and the two without the limit's sentence are paused. At step 15 neither of the two has gained or lost (+0.031 and −0.004 on the training families, standard error 0.025). With two jobs a 27B member advances about ten steps a day. The queue's share for low-priority jobs swings between three cards and none within hours. It has stopped jobs after ten minutes and after thirteen hours, and every restart spends up to an hour fetching the weights.
- 4B on the local cards. At 5e-5 both members gained a little on the training families and as much on families they never trained on, mostly by writing more programs that run. At 1e-4 both rose and then fell below their start, one into answers too long to finish and one into short programs without an improvement phase. In a pilot of 150 steps the gain holds but stays small. The member at 5e-5 gained 0.065 on the training families by step 75 and stood at 0.050 at step 100 (standard error 0.023). The member at 2.5e-5 gained 0.045 by step 50 and stood at 0.022 at step 100. On families they never trained on, the two stood 0.006 and 0.037 above their start at step 100. So a member gains about 0.04 in its first 50 steps and no more after that, within the noise of a probe. A second member at 5e-5 follows.
- Why answers grow. Two tests on the 4B at 1e-4 show that the growth comes with the credit. A member whose credits are shuffled does not grow its answers. It shortens them, and loses 0.11 in fifteen updates where a member with earned credit loses 0.03, so at this rate the updates themselves do more damage than the credit teaches. A member that learns only from its better attempts grows its answers like the others. An audit traced the first and largest change to the first update, which moves every adapter weight by the full learning rate.
- Changes for new runs. The learning rate now rises over the first ten steps. On the 4B at 1e-4 this made two members part within 30 steps, one gaining 0.035 and one losing 0.02, where without it both had fallen. Three more members are followed at that rate for 100 steps. A sentence that states the answer limit in the first message was tried and withdrawn: it cost the untrained 27B programs that run. The second 27B pilot was prepared with it and its two running members keep it.

The long run's model, place, size, learning rate and update rule are decided at the check-in after the pilots, and it needs its own protocol.
